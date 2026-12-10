import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from fastapi import HTTPException

from app.classifier import (
    DEFAULT_RERANK_CANDIDATE_LIMIT,
    build_query_embedding_text,
    build_rerank_query_text,
    get_classification_cache_headers,
    get_embedding,
    perform_classification,
    perform_semantic_search,
    rerank_candidates,
    sanitize_query_text,
)
from app.classifier_config import CLASSIFIER_CONFIG
from app.embedder import EmbeddingResponseError, OpenRouterEmbedder
from app.id_lookup import normalize_original_id_for_lookup

EMBED_MODEL = "qwen/qwen3-embedding-8b"


def _first_classifier_with_version() -> tuple[str, str]:
    classifier_type, config = next(
        (name, cfg) for name, cfg in CLASSIFIER_CONFIG.items() if cfg.get("versions")
    )
    version = next(iter(config["versions"]))
    return classifier_type, version


def _version_for_classifier(classifier_type: str) -> str:
    return next(iter(CLASSIFIER_CONFIG[classifier_type]["versions"]))


class SanitizeQueryTextTests(unittest.TestCase):
    def test_accepts_long_benign_text(self) -> None:
        query = ("industrial pump assembly " * 100).strip()

        sanitized = sanitize_query_text(query)

        self.assertEqual(sanitized, query)

    def test_accepts_numeric_classification_codes(self) -> None:
        for code in ("8471.30-0000", "2525", "2525.10", "25251000", "25252525"):
            with self.subTest(code=code):
                self.assertEqual(sanitize_query_text(code), code)

    def test_accepts_queries_containing_repeated_25_or_short_hex_words(self) -> None:
        for query in (
            "CAT 2525",
            "CAD 3D",
            "cafe 2",
            "beef 2",
            "decaf 1",
            "face 3d",
            "25% off",
            "discount %25%25 off",
        ):
            with self.subTest(query=query):
                self.assertEqual(sanitize_query_text(query), query)

    def test_accepts_pasted_specs_with_many_numeric_values(self) -> None:
        spec = (
            "Industrial pump 2024 2025 1000W 1200mm 1500mm "
            "2000 2400 3000 3600 4000 5000 6000 7000 8000"
        )

        self.assertEqual(sanitize_query_text(spec), spec)

    def test_rejects_suspicious_percent_encoding_pattern(self) -> None:
        for query in ("foo%25%25%25bar", "foo%252525bar", "foo%25252520bar"):
            with self.subTest(query=query):
                with self.assertRaises(HTTPException) as ctx:
                    sanitize_query_text(query)

                self.assertEqual(ctx.exception.status_code, 400)
                self.assertIn("suspicious URL encoding patterns", ctx.exception.detail)

    def test_rejects_repeated_mixed_hex_sequences(self) -> None:
        query = " ".join(
            [
                "a1b2",
                "c3d4",
                "e5f6",
                "1a2b",
                "3c4d",
                "5e6f",
                "7a8b",
                "9c0d",
                "1e2f",
                "3a4b",
            ]
        )

        with self.assertRaises(HTTPException) as ctx:
            sanitize_query_text(query)

        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("suspicious hex encoding patterns", ctx.exception.detail)

    def test_rejects_long_hex_heavy_encoded_garbage(self) -> None:
        with self.assertRaises(HTTPException) as ctx:
            sanitize_query_text("abcdefabcdefabcdefabcdefabcdef12")

        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("encoded garbage", ctx.exception.detail)

    def test_rejects_too_short_query(self) -> None:
        with self.assertRaises(HTTPException) as ctx:
            sanitize_query_text("a")

        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("too short", ctx.exception.detail)

    def test_rejects_too_long_query(self) -> None:
        with self.assertRaises(HTTPException) as ctx:
            sanitize_query_text("x" * 4001)

        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("too long", ctx.exception.detail)


class OriginalIdNormalizationTests(unittest.TestCase):
    def test_formatted_and_unformatted_ids_normalize_equally(self) -> None:
        self.assertEqual(
            normalize_original_id_for_lookup("03111000-2"),
            normalize_original_id_for_lookup("031110002"),
        )

    def test_punctuation_and_spaces_are_removed(self) -> None:
        self.assertEqual(
            normalize_original_id_for_lookup(" 03.111-000/2 "),
            "3111002",
        )

    def test_leading_and_trailing_zero_behavior_is_preserved(self) -> None:
        self.assertEqual(normalize_original_id_for_lookup("0008471000"), "8471")
        self.assertEqual(normalize_original_id_for_lookup("000"), "000")

    def test_alphanumeric_ids_casefold(self) -> None:
        self.assertEqual(normalize_original_id_for_lookup("EC000123"), "ec000123")


class ClassificationContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.classifier_type, cls.version = _first_classifier_with_version()

    def test_invalid_classifier_returns_not_found(self) -> None:
        with self.assertRaises(HTTPException) as ctx:
            perform_classification(
                embed_client=object(),
                qdrant_client=object(),
                query="industrial pump",
                classifier_type="DOES_NOT_EXIST",
                version=None,
                quantization_cache={},
                reranker=None,
            )

        self.assertEqual(ctx.exception.status_code, 404)

    def test_invalid_version_returns_not_found(self) -> None:
        with self.assertRaises(HTTPException) as ctx:
            perform_classification(
                embed_client=object(),
                qdrant_client=object(),
                query="industrial pump",
                classifier_type=self.classifier_type,
                version="missing-version",
                quantization_cache={},
                reranker=None,
            )

        self.assertEqual(ctx.exception.status_code, 404)

    def test_reranking_is_used_when_no_id_matches_exist(self) -> None:
        semantic_results = [
            {
                "id": "semantic-1",
                "score": 0.41,
                "payload": {"original_id": "1234", "class_name": "Pump body"},
            },
            {
                "id": "semantic-2",
                "score": 0.39,
                "payload": {"original_id": "5678", "class_name": "Pump casing"},
            },
        ]
        reranked_results = [
            {
                "id": "semantic-2",
                "score": 0.39,
                "rerank_relevance_score": 0.91,
                "payload": {"original_id": "5678", "class_name": "Pump casing"},
            },
            {
                "id": "semantic-1",
                "score": 0.41,
                "rerank_relevance_score": 0.52,
                "payload": {"original_id": "1234", "class_name": "Pump body"},
            },
        ]

        with (
            patch("app.classifier.perform_exact_id_search", return_value=([], [])),
            patch("app.classifier.perform_partial_id_search", return_value=[]),
            patch(
                "app.classifier.get_embedding",
                return_value=[0.1, 0.2, 0.3],
            ) as embedding_mock,
            patch(
                "app.classifier.perform_semantic_search",
                return_value=semantic_results,
            ) as semantic_mock,
            patch(
                "app.classifier.rerank_candidates",
                return_value=reranked_results,
            ) as rerank_mock,
        ):
            result = perform_classification(
                embed_client=object(),
                qdrant_client=object(),
                query="industrial pump",
                classifier_type=self.classifier_type,
                version=self.version,
                top_k=2,
                quantization_cache={},
                reranker=object(),
            )

        self.assertEqual(
            [item["id"] for item in result["results"]],
            ["semantic-2", "semantic-1"],
        )
        self.assertEqual(result["query"], "industrial pump")
        expected_embedding_text = build_query_embedding_text(
            "industrial pump",
            CLASSIFIER_CONFIG[self.classifier_type]["query_instruction"],
        )
        self.assertEqual(
            embedding_mock.call_args.kwargs["text"],
            expected_embedding_text,
        )
        self.assertEqual(result["results"][0]["score"], 0.91)
        self.assertEqual(
            semantic_mock.call_args.kwargs["top_k"],
            DEFAULT_RERANK_CANDIDATE_LIMIT,
        )
        rerank_mock.assert_called_once()
        self.assertEqual(rerank_mock.call_args.kwargs["top_k"], 2)
        self.assertEqual(
            rerank_mock.call_args.kwargs["rerank_top_n"],
            DEFAULT_RERANK_CANDIDATE_LIMIT,
        )
        self.assertEqual(
            rerank_mock.call_args.kwargs["rerank_instruction"],
            CLASSIFIER_CONFIG[self.classifier_type]["rerank_instruction"],
        )

    def test_rerank_candidate_pool_depends_on_top_k_and_classifier(self) -> None:
        cases = [
            ("ETIM", 10, 50),
            ("ETIM", 30, 50),
            ("ETIM", 100, 100),
            ("UNSPSC", 10, 100),
            ("UNSPSC", 100, 100),
        ]
        for classifier_type, top_k, expected_pool in cases:
            with (
                self.subTest(classifier_type=classifier_type, top_k=top_k),
                patch("app.classifier.perform_exact_id_search", return_value=([], [])),
                patch("app.classifier.perform_partial_id_search", return_value=[]),
                patch("app.classifier.get_embedding", return_value=[0.1]),
                patch(
                    "app.classifier.perform_semantic_search",
                    return_value=[
                        {"id": "s", "score": 0.4, "payload": {"original_id": "1"}}
                    ],
                ) as semantic_mock,
                patch(
                    "app.classifier.rerank_candidates", return_value=[]
                ) as rerank_mock,
            ):
                perform_classification(
                    embed_client=object(),
                    qdrant_client=object(),
                    query="industrial pump",
                    classifier_type=classifier_type,
                    version=_version_for_classifier(classifier_type),
                    top_k=top_k,
                    quantization_cache={},
                    reranker=object(),
                )
                self.assertEqual(semantic_mock.call_args.kwargs["top_k"], expected_pool)
                self.assertEqual(
                    rerank_mock.call_args.kwargs["rerank_top_n"], expected_pool
                )

    def test_semantic_search_uses_display_top_k_without_reranking(self) -> None:
        semantic_results = [
            {
                "id": "semantic-1",
                "score": 0.41,
                "payload": {"original_id": "1234", "class_name": "Pump body"},
            },
            {
                "id": "semantic-2",
                "score": 0.39,
                "payload": {"original_id": "5678", "class_name": "Pump casing"},
            },
        ]

        with (
            patch("app.classifier.perform_exact_id_search", return_value=([], [])),
            patch("app.classifier.perform_partial_id_search", return_value=[]),
            patch("app.classifier.get_embedding", return_value=[0.1, 0.2, 0.3]),
            patch(
                "app.classifier.perform_semantic_search",
                return_value=semantic_results,
            ) as semantic_mock,
            patch("app.classifier.rerank_candidates") as rerank_mock,
        ):
            result = perform_classification(
                embed_client=object(),
                qdrant_client=object(),
                query="industrial pump",
                classifier_type=self.classifier_type,
                version=self.version,
                top_k=2,
                quantization_cache={},
                reranker=None,
            )

        self.assertEqual(
            [item["id"] for item in result["results"]],
            ["semantic-1", "semantic-2"],
        )
        self.assertEqual(semantic_mock.call_args.kwargs["top_k"], 2)
        rerank_mock.assert_not_called()

    def test_non_unspsc_classifiers_use_exact_qdrant_search(self) -> None:
        semantic_results = [
            {
                "id": "semantic-1",
                "score": 0.41,
                "payload": {"original_id": "1234", "class_name": "Pump body"},
            }
        ]

        with (
            patch("app.classifier.perform_exact_id_search", return_value=([], [])),
            patch("app.classifier.perform_partial_id_search", return_value=[]),
            patch("app.classifier.get_embedding", return_value=[0.1, 0.2, 0.3]),
            patch(
                "app.classifier.perform_semantic_search",
                return_value=semantic_results,
            ) as semantic_mock,
        ):
            perform_classification(
                embed_client=object(),
                qdrant_client=object(),
                query="industrial pump",
                classifier_type="ETIM",
                version=_version_for_classifier("ETIM"),
                top_k=1,
                quantization_cache={},
                reranker=None,
            )

        self.assertTrue(semantic_mock.call_args.kwargs["search_exact"])

    def test_unspsc_classifier_keeps_approximate_qdrant_search(self) -> None:
        semantic_results = [
            {
                "id": "semantic-1",
                "score": 0.41,
                "payload": {"original_id": "1234", "class_name": "Pump body"},
            }
        ]

        with (
            patch("app.classifier.perform_exact_id_search", return_value=([], [])),
            patch("app.classifier.perform_partial_id_search", return_value=[]),
            patch("app.classifier.get_embedding", return_value=[0.1, 0.2, 0.3]),
            patch(
                "app.classifier.perform_semantic_search",
                return_value=semantic_results,
            ) as semantic_mock,
        ):
            perform_classification(
                embed_client=object(),
                qdrant_client=object(),
                query="laptop computer",
                classifier_type="UNSPSC",
                version=_version_for_classifier("UNSPSC"),
                top_k=1,
                quantization_cache={},
                reranker=None,
            )

        self.assertFalse(semantic_mock.call_args.kwargs["search_exact"])

    def test_build_query_embedding_text_adds_instruction(self) -> None:
        result = build_query_embedding_text("industrial pump", "Find matching codes.")

        self.assertEqual(
            result,
            "Instruct: Find matching codes.\nQuery:industrial pump",
        )

    def test_beta_embedding_keeps_template_and_rerank_puts_instruction_last(
        self,
    ) -> None:
        from app.classifier import QueryFormat

        semantic_text = "bolt\n\nThreaded fastener"
        self.assertEqual(
            build_query_embedding_text(semantic_text, " Find matching codes. "),
            "Instruct: Find matching codes.\nQuery:bolt\n\nThreaded fastener",
        )
        self.assertEqual(
            build_rerank_query_text(
                semantic_text, " Find matching codes. ", QueryFormat.INPUT_FIRST
            ),
            "bolt\n\nThreaded fastener\n\nFind matching codes.",
        )

    def test_build_query_embedding_text_returns_query_without_instruction(self) -> None:
        self.assertEqual(
            build_query_embedding_text("industrial pump", None),
            "industrial pump",
        )
        self.assertEqual(
            build_query_embedding_text("industrial pump", ""),
            "industrial pump",
        )
        self.assertEqual(
            build_query_embedding_text("industrial pump", "   "),
            "industrial pump",
        )

    def test_build_rerank_query_text_adds_instruction(self) -> None:
        result = build_rerank_query_text("industrial pump", "Find matching codes.")

        self.assertEqual(
            result,
            "Find matching codes.\nQuery: industrial pump",
        )

    def test_build_rerank_query_text_returns_query_without_instruction(self) -> None:
        self.assertEqual(
            build_rerank_query_text("industrial pump", None),
            "industrial pump",
        )
        self.assertEqual(
            build_rerank_query_text("industrial pump", ""),
            "industrial pump",
        )
        self.assertEqual(
            build_rerank_query_text("industrial pump", "   "),
            "industrial pump",
        )

    def test_rerank_failure_preserves_semantic_scores(self) -> None:
        semantic_results = [
            {
                "id": "semantic-1",
                "score": 0.41,
                "payload": {"original_id": "1234", "class_name": "Pump body"},
            },
            {
                "id": "semantic-2",
                "score": 0.39,
                "payload": {"original_id": "5678", "class_name": "Pump casing"},
            },
        ]
        reranker = Mock()
        reranker.rerank.side_effect = RuntimeError("down")

        result = rerank_candidates(
            reranker=reranker,
            query="industrial pump",
            candidates=semantic_results,
            top_k=2,
            rerank_top_n=2,
        )

        self.assertEqual([item["score"] for item in result], [0.41, 0.39])
        self.assertTrue(all(item["score"] != 0.0 for item in result))
        self.assertTrue(all("rerank_relevance_score" not in item for item in result))

    def test_rerank_documents_use_payload_context(self) -> None:
        from app.classifier import _default_rerank_document

        cases = {
            "plain": (
                {"class_name": "Pumps", "definition": "Devices that move fluids."},
                "Pumps - Definition: Devices that move fluids.",
            ),
            "etim": (
                {
                    "class_name": "Electric strike for doors",
                    "definition": "An electromechanical locking device.",
                    "parent_group_name": "Electric strikes",
                    "synonyms": "['Door code opener', 'Electric strike for doors', 'Door code opener']",
                },
                "Electric strike for doors - Group: Electric strikes - "
                "Also known as: Door code opener - "
                "Definition: An electromechanical locking device.",
            ),
            "emdn": (
                {
                    "class_name": "PYRUVATE",
                    "definition": "IN VITRO DIAGNOSTIC MEDICAL DEVICES > REAGENTS",
                    "hierarchy": "Category: IN VITRO DIAGNOSTIC MEDICAL DEVICES",
                },
                "PYRUVATE - Hierarchy: IN VITRO DIAGNOSTIC MEDICAL DEVICES > REAGENTS",
            ),
            "definition only": (
                {"definition": "Live horses -> Other"},
                "Live horses -> Other",
            ),
            "malformed synonyms": (
                {"class_name": "Valve", "synonyms": "not a list"},
                "Valve",
            ),
            "uk sic 2007 ons leaf": (
                {
                    "class_name": "Business and domestic software development",
                    "definition": (
                        "Computer programming, consultancy and related activities > "
                        "Computer programming activities"
                    ),
                    "hierarchy": [
                        {
                            "level": 1,
                            "code": "J",
                            "title": "Information and communication",
                        },
                        {
                            "level": 2,
                            "code": "62",
                            "title": "Computer programming, consultancy and related activities",
                        },
                        {
                            "level": 3,
                            "code": "620",
                            "title": "Computer programming, consultancy and related activities",
                        },
                        {
                            "level": 4,
                            "code": "6201",
                            "title": "Computer programming activities",
                        },
                        {
                            "level": 5,
                            "code": "62012",
                            "title": "Business and domestic software development",
                        },
                    ],
                },
                "Business and domestic software development - Hierarchy: "
                "Computer programming, consultancy and related activities > "
                "Computer programming activities",
            ),
            "uk sic 2007 companies house standalone": (
                {
                    "class_name": "Dormant Company",
                    "definition": "Companies House filing code for a dormant company.",
                    "hierarchy": [
                        {"level": 5, "code": "99999", "title": "Dormant Company"}
                    ],
                },
                "Dormant Company - Definition: Companies House filing code for a dormant company.",
            ),
            "uk sic 2026 leaf with notes": (
                {
                    "class_name": "AI software development",
                    "definition": "Includes:\n- design of AI models",
                    "hierarchy": [
                        {
                            "level": 1,
                            "code": "K",
                            "title": "Information service activities",
                        },
                        {
                            "level": 2,
                            "code": "62",
                            "title": "Computer programming, consultancy and related activities",
                        },
                        {
                            "level": 3,
                            "code": "621",
                            "title": "Computer programming activities",
                        },
                        {
                            "level": 4,
                            "code": "6213",
                            "title": "Computer programming activities",
                        },
                        {
                            "level": 5,
                            "code": "62131",
                            "title": "AI software development",
                        },
                    ],
                },
                "AI software development - Hierarchy: "
                "Computer programming, consultancy and related activities > "
                "Computer programming activities - "
                "Definition: Includes:\n- design of AI models",
            ),
            "uk sic 2026 class-level leaf with notes": (
                {
                    "class_name": "Growing of cereals, other than rice, leguminous crops and oil seeds",
                    "definition": "This class includes:\n- growing of cereals",
                    "hierarchy": [
                        {
                            "level": 1,
                            "code": "A",
                            "title": "Agriculture, forestry and fishing",
                        },
                        {
                            "level": 2,
                            "code": "01",
                            "title": "Crop and animal production, hunting and related service activities",
                        },
                        {
                            "level": 3,
                            "code": "011",
                            "title": "Growing of non-perennial crops",
                        },
                        {
                            "level": 4,
                            "code": "01110",
                            "title": "Growing of cereals, other than rice, leguminous crops and oil seeds",
                        },
                    ],
                },
                "Growing of cereals, other than rice, leguminous crops and oil seeds - "
                "Hierarchy: Crop and animal production, hunting and related service activities > "
                "Growing of non-perennial crops - "
                "Definition: This class includes:\n- growing of cereals",
            ),
            "structured hierarchy without definition": (
                {
                    "class_name": "Growing of sugar cane",
                    "definition": "",
                    "hierarchy": [
                        {
                            "level": 1,
                            "code": "A",
                            "title": "Agriculture, forestry and fishing",
                        },
                        {
                            "level": 2,
                            "code": "01",
                            "title": "Crop and animal production, hunting and related service activities",
                        },
                        {
                            "level": 3,
                            "code": "011",
                            "title": "Growing of non-perennial crops",
                        },
                        {
                            "level": 4,
                            "code": "01140",
                            "title": "Growing of sugar cane",
                        },
                    ],
                },
                "Growing of sugar cane - "
                "Hierarchy: Crop and animal production, hunting and related service activities > "
                "Growing of non-perennial crops",
            ),
        }
        for name, (payload, expected) in cases.items():
            with self.subTest(name):
                self.assertEqual(
                    _default_rerank_document({"payload": payload}), expected
                )

    def test_rerank_wraps_query_instruction_and_limits_response(self) -> None:
        semantic_results = [
            {
                "id": f"semantic-{index}",
                "score": 0.5,
                "payload": {
                    "original_id": str(index),
                    "class_name": f"Pump part {index}",
                },
            }
            for index in range(DEFAULT_RERANK_CANDIDATE_LIMIT)
        ]
        reranker = Mock()
        reranker.rerank.return_value = [
            0.52,
            0.91,
            *([0.1] * (DEFAULT_RERANK_CANDIDATE_LIMIT - 2)),
        ]

        result = rerank_candidates(
            reranker=reranker,
            query="industrial pump",
            candidates=semantic_results,
            top_k=2,
            rerank_top_n=DEFAULT_RERANK_CANDIDATE_LIMIT,
            rerank_instruction="Find matching codes.",
        )

        reranker.rerank.assert_called_once()
        call_args = reranker.rerank.call_args.args
        self.assertEqual(
            call_args[0],
            "Find matching codes.\nQuery: industrial pump",
        )
        self.assertEqual(
            len(call_args[1]),
            DEFAULT_RERANK_CANDIDATE_LIMIT,
        )
        self.assertEqual(
            [item["id"] for item in result],
            ["semantic-1", "semantic-0"],
        )
        self.assertEqual(result[0]["rerank_relevance_score"], 0.91)
        self.assertEqual(result[1]["rerank_relevance_score"], 0.52)


class QdrantSemanticSearchTests(unittest.TestCase):
    def test_semantic_search_passes_exact_search_param(self) -> None:
        captured = {}

        def query_points(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(points=[])

        client = SimpleNamespace(query_points=query_points)

        results = perform_semantic_search(
            qdrant_client=client,
            collection_name="products",
            query_embedding=[0.1, 0.2, 0.3],
            search_exact=True,
        )

        self.assertEqual(results, [])
        self.assertTrue(captured["search_params"].exact)

    def test_semantic_search_defaults_to_approximate(self) -> None:
        captured = {}

        def query_points(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(points=[])

        client = SimpleNamespace(query_points=query_points)

        perform_semantic_search(
            qdrant_client=client,
            collection_name="products",
            query_embedding=[0.1, 0.2, 0.3],
        )

        self.assertFalse(captured["search_params"].exact)


def _embedder(**kwargs) -> Mock:
    return Mock(spec=OpenRouterEmbedder, **kwargs)


class EmbeddingAndCacheHeaderTests(unittest.TestCase):
    def test_embedding_request_passes_model_dimensions_and_budget(self) -> None:
        client = _embedder(**{"embed.return_value": [0.1, 0.2, 0.3]})

        result = get_embedding(
            client, EMBED_MODEL, "industrial pump", embed_dims=3, max_seconds=4.5
        )

        self.assertEqual(result, [0.1, 0.2, 0.3])
        client.embed.assert_called_once_with(
            "industrial pump", model=EMBED_MODEL, dimensions=3, max_seconds=4.5
        )

    def test_embedding_failures_return_stable_http_exception(self) -> None:
        request = httpx.Request("POST", "https://openrouter.ai/api/v1/embeddings")
        failures = [
            RuntimeError("boom"),
            EmbeddingResponseError("OpenRouter embedding error: upstream failed"),
            httpx.HTTPStatusError(
                "bad request", request=request, response=httpx.Response(400)
            ),
            httpx.ReadTimeout("slow", request=request),
        ]
        for failure in failures:
            with self.subTest(failure=type(failure).__name__):
                client = _embedder(**{"embed.side_effect": failure})

                with self.assertRaises(HTTPException) as ctx:
                    get_embedding(client, EMBED_MODEL, "industrial pump")

                self.assertEqual(ctx.exception.status_code, 500)
                self.assertEqual(
                    ctx.exception.detail,
                    "Failed to generate embedding for classification",
                )

    def test_embedding_dimension_mismatch_returns_stable_http_exception(self) -> None:
        client = _embedder(**{"embed.return_value": [0.1, 0.2]})

        with self.assertRaises(HTTPException) as ctx:
            get_embedding(client, EMBED_MODEL, "industrial pump", embed_dims=3)

        self.assertEqual(ctx.exception.status_code, 500)
        self.assertEqual(
            ctx.exception.detail,
            "Failed to generate embedding for classification",
        )

    def test_cache_headers_match_cloudflare_policy(self) -> None:
        headers = get_classification_cache_headers()

        self.assertEqual(
            headers["Cache-Control"],
            "public, max-age=86400, stale-while-revalidate=604800",
        )
        self.assertEqual(
            headers["Cloudflare-CDN-Cache-Control"],
            "public, max-age=604800, stale-while-revalidate=604800",
        )
        self.assertEqual(headers["Vary"], "Accept-Encoding")
        self.assertNotIn("Expires", headers)


if __name__ == "__main__":
    unittest.main()
