import asyncio
import time
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from fastapi import FastAPI
from starlette.requests import Request

from app import main
from app.classification_executor import ClassificationQueueFull
from app.classifier import complete_classification, prepare_classification
from app.classifier_config import CLASSIFIER_CONFIG
from app.classifier_page_delivery import (
    BaseExampleCache,
    BaseExampleKey,
    canonical_base_example_key,
    get_default_top_k,
    maybe_seed_classifier_page_results,
    normalize_product_description,
    warm_base_example_cache,
)
from tests.helpers import (
    build_classification_outcome,
    build_classification_service,
    build_web_test_app,
    event_loop_turn,
)


def _sample_results(class_name: str = "Notebook computers") -> list[dict[str, Any]]:
    return [
        {
            "score": 0.95,
            "payload": {
                "original_id": "43211503",
                "class_name": class_name,
                "definition": "Portable personal computers.",
            },
        },
        {
            "score": 0.85,
            "payload": {
                "original_id": "43211507",
                "class_name": "Desktop computers",
                "definition": "Stationary personal computers.",
            },
        },
        {
            "score": 0.75,
            "payload": {
                "original_id": "43211509",
                "class_name": "Tablet computers",
                "definition": "Touchscreen mobile computers.",
            },
        },
    ]


def _classification_result(
    query: str,
    *,
    class_name: str = "Notebook computers",
    version_name: str = "UNv260801 (27 Sep 2026)",
    results: list[dict[str, Any]] | None = None,
    rerank_degraded: bool = False,
) -> dict[str, Any]:
    return {
        "results": _sample_results(class_name) if results is None else results,
        "version_config": {"base_url": "https://codes.test/", "tooltip": ""},
        "version_name": version_name,
        "collection_name": "test_collection",
        "query": query,
        "rerank_degraded": rerank_degraded,
    }


async def _get(app: FastAPI, path: str) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://testserver"
    ) as client:
        return await client.get(path)


class CanonicalBaseExampleKeyTests(unittest.TestCase):
    def test_returns_key_only_for_canonical_default_example(self) -> None:
        config = CLASSIFIER_CONFIG["ISIC"]
        versions = list(config["versions"])
        first_version = versions[0]
        second_version = versions[1]
        example = normalize_product_description(config["example"])
        default_top_k = get_default_top_k("ISIC")

        self.assertEqual(
            canonical_base_example_key(" isic ", first_version, default_top_k, example),
            BaseExampleKey(
                classifier_type="ISIC",
                version=first_version,
                top_k=default_top_k,
            ),
        )
        self.assertIsNone(
            canonical_base_example_key("UNKNOWN", first_version, default_top_k, example)
        )
        self.assertIsNone(
            canonical_base_example_key("ISIC", second_version, default_top_k, example)
        )
        self.assertIsNone(
            canonical_base_example_key(
                "ISIC", first_version, default_top_k + 1, example
            )
        )
        self.assertIsNone(
            canonical_base_example_key(
                "ISIC", first_version, default_top_k, "custom query"
            )
        )


class BaseExampleCacheRouteTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.addCleanup(patch.stopall)
        self.now = 100.0
        self.cache = BaseExampleCache(ttl_seconds=60.0, clock=lambda: self.now)
        self.app = build_web_test_app(base_example_cache=self.cache)
        patch(
            "app.web.is_verified_google_search_crawler_request",
            new=AsyncMock(return_value=False),
        ).start()
        self.rate_limited = patch(
            "app.classifier_page_delivery.lookup_rate_limit_exceeded",
            new=AsyncMock(return_value=False),
        ).start()
        self.classify = patch(
            "app.classification_service.perform_classification"
        ).start()
        self.classify.side_effect = lambda **kwargs: _classification_result(
            kwargs["query"],
            version_name=kwargs["version"] or "v1",
        )

    async def test_canonical_base_page_caches_and_serves_tracking_urls_unlocked_past_rate_limit(
        self,
    ) -> None:
        first = await _get(self.app, "/UNSPSC/")
        self.assertEqual(first.status_code, 200)
        self.assertEqual(self.classify.call_count, 1)

        patch("app.classifier_page_delivery.RESULT_LOCK_ENABLED", True).start()
        patch("app.web.RESULT_LOCK_ENABLED", True).start()
        self.rate_limited.return_value = True
        self.rate_limited.reset_mock()

        second = await _get(self.app, "/UNSPSC/?utm_source=google")

        self.assertEqual(second.status_code, 200)
        self.assertEqual(self.classify.call_count, 1)
        self.rate_limited.assert_not_awaited()
        self.assertIn("Notebook computers", second.text)
        self.assertIn("Desktop computers", second.text)
        self.assertIn("Tablet computers", second.text)
        self.assertNotIn("data-result-lock", second.text)

    async def test_non_canonical_base_requests_and_query_pages_bypass_cache(
        self,
    ) -> None:
        first_unspsc = await _get(self.app, "/UNSPSC/")
        self.assertEqual(first_unspsc.status_code, 200)
        self.assertEqual(self.classify.call_count, 1)

        custom_top_k = await _get(self.app, "/UNSPSC/?top_k=7")
        self.assertEqual(custom_top_k.status_code, 200)
        self.assertEqual(self.classify.call_count, 2)
        self.assertEqual(self.classify.call_args.kwargs["top_k"], 7)

        isic_versions = list(CLASSIFIER_CONFIG["ISIC"]["versions"])
        non_default_version = isic_versions[1]
        non_default_res = await _get(
            self.app, f"/ISIC/?version={non_default_version.replace(' ', '%20')}"
        )
        self.assertEqual(non_default_res.status_code, 200)
        self.assertEqual(self.classify.call_count, 3)
        isic_default_key = BaseExampleKey(
            classifier_type="ISIC",
            version=isic_versions[0],
            top_k=get_default_top_k("ISIC"),
        )
        self.assertIsNone(self.cache.get(isic_default_key))
        self.assertIsNone(
            self.cache.get(
                BaseExampleKey(
                    classifier_type="ISIC",
                    version=non_default_version,
                    top_k=get_default_top_k("ISIC"),
                )
            )
        )

        patch(
            "app.web.is_verified_google_search_crawler_request",
            new=AsyncMock(return_value=True),
        ).start()
        query_page = await _get(self.app, "/UNSPSC/laptop_computer/")
        self.assertEqual(query_page.status_code, 200)
        self.assertEqual(self.classify.call_count, 4)
        self.assertEqual(self.classify.call_args.kwargs["query"], "laptop computer")

    async def test_ttl_expiry_reclassifies_and_refreshes_entry(self) -> None:
        self.classify.side_effect = [
            _classification_result("first", class_name="First cached result"),
            _classification_result("second", class_name="Refreshed cached result"),
        ]

        first = await _get(self.app, "/UNSPSC/")
        self.assertIn("First cached result", first.text)
        self.assertEqual(self.classify.call_count, 1)

        self.now += 59.0
        still_warm = await _get(self.app, "/UNSPSC/")
        self.assertIn("First cached result", still_warm.text)
        self.assertEqual(self.classify.call_count, 1)

        self.now += 1.0
        refreshed = await _get(self.app, "/UNSPSC/")
        self.assertIn("Refreshed cached result", refreshed.text)
        self.assertEqual(self.classify.call_count, 2)

        after_refresh = await _get(self.app, "/UNSPSC/")
        self.assertIn("Refreshed cached result", after_refresh.text)
        self.assertEqual(self.classify.call_count, 2)

    async def test_classification_failure_and_queue_full_are_not_cached(self) -> None:
        self.classify.side_effect = [
            RuntimeError("upstream timeout"),
            ClassificationQueueFull(),
            _classification_result("recovered", class_name="Recovered result"),
        ]

        failed = await _get(self.app, "/UNSPSC/")
        self.assertEqual(failed.status_code, 200)
        self.assertEqual(self.classify.call_count, 1)

        overloaded = await _get(self.app, "/UNSPSC/")
        self.assertEqual(overloaded.status_code, 200)
        self.assertEqual(self.classify.call_count, 2)

        recovered = await _get(self.app, "/UNSPSC/")
        self.assertEqual(recovered.status_code, 200)
        self.assertIn("Recovered result", recovered.text)
        self.assertEqual(self.classify.call_count, 3)

        cached = await _get(self.app, "/UNSPSC/")
        self.assertIn("Recovered result", cached.text)
        self.assertEqual(self.classify.call_count, 3)

    async def test_empty_and_rerank_degraded_outcomes_are_not_cached(self) -> None:
        unspsc_config = CLASSIFIER_CONFIG["UNSPSC"]
        first_version = next(iter(unspsc_config["versions"]))
        example = normalize_product_description(unspsc_config["example"])
        key = canonical_base_example_key(
            "UNSPSC", first_version, get_default_top_k("UNSPSC"), example
        )
        assert key is not None

        self.classify.side_effect = [
            _classification_result(example, results=[]),
            _classification_result(
                example,
                class_name="Degraded result",
                rerank_degraded=True,
            ),
            _classification_result(
                example,
                class_name="Healthy result",
                rerank_degraded=False,
            ),
        ]

        empty_res = await _get(self.app, "/UNSPSC/")
        self.assertEqual(empty_res.status_code, 200)
        self.assertEqual(self.classify.call_count, 1)
        self.assertIsNone(self.cache.get(key))

        degraded_res = await _get(self.app, "/UNSPSC/")
        self.assertEqual(degraded_res.status_code, 200)
        self.assertIn("Degraded result", degraded_res.text)
        self.assertEqual(self.classify.call_count, 2)
        self.assertIsNone(self.cache.get(key))

        healthy_res = await _get(self.app, "/UNSPSC/")
        self.assertEqual(healthy_res.status_code, 200)
        self.assertIn("Healthy result", healthy_res.text)
        self.assertEqual(self.classify.call_count, 3)
        self.assertIsNotNone(self.cache.get(key))

        cached_res = await _get(self.app, "/UNSPSC/")
        self.assertEqual(cached_res.status_code, 200)
        self.assertIn("Healthy result", cached_res.text)
        self.assertEqual(self.classify.call_count, 3)

    async def test_query_ssr_matching_canonical_example_bypasses_cache_reads_and_writes(
        self,
    ) -> None:
        unspsc_config = CLASSIFIER_CONFIG["UNSPSC"]
        first_version = next(iter(unspsc_config["versions"]))
        example = normalize_product_description(unspsc_config["example"])
        top_k = get_default_top_k("UNSPSC")
        key = canonical_base_example_key("UNSPSC", first_version, top_k, example)
        assert key is not None

        request = Request(
            {
                "type": "http",
                "app": self.app,
                "method": "GET",
                "path": "/UNSPSC/",
                "headers": [],
                "query_string": b"",
            }
        )

        (
            seeded_results,
            is_default,
            trigger_search,
            ssr_state,
        ) = await maybe_seed_classifier_page_results(
            request,
            "UNSPSC",
            example,
            unspsc_config["example"],
            first_version,
            top_k,
            allow_query_ssr=True,
        )
        self.assertEqual(self.classify.call_count, 1)
        self.assertFalse(is_default)
        self.assertFalse(trigger_search)
        self.assertEqual(ssr_state, "success")
        self.assertIsNone(self.cache.get(key))

        cached_outcome = build_classification_outcome(
            results=_sample_results("Cached base outcome"),
            version_name=first_version,
            query=example,
        )
        self.cache.set(key, cached_outcome)
        self.classify.side_effect = lambda **kwargs: _classification_result(
            kwargs["query"],
            class_name="Fresh query SSR result",
            version_name=first_version,
        )

        seeded_results, _, _, ssr_state = await maybe_seed_classifier_page_results(
            request,
            "UNSPSC",
            example,
            unspsc_config["example"],
            first_version,
            top_k,
            allow_query_ssr=True,
        )
        self.assertEqual(self.classify.call_count, 2)
        self.assertEqual(ssr_state, "success")
        results_for_query = seeded_results["results_for_query"]
        assert isinstance(results_for_query, list)
        self.assertEqual(
            results_for_query[0]["payload"]["class_name"],
            "Fresh query SSR result",
        )
        self.assertIs(self.cache.get(key), cached_outcome)


class CompleteClassificationRerankDegradedTests(unittest.IsolatedAsyncioTestCase):
    def _build_clients(self) -> tuple[MagicMock, MagicMock, str]:
        config = CLASSIFIER_CONFIG["UNSPSC"]
        embed_dims = config.get("embed_dims") or 8
        embed_client = MagicMock()
        embed_client.embed.return_value = [0.1] * embed_dims
        qdrant_client = MagicMock()
        qdrant_client.scroll.return_value = ([], None)
        qdrant_client.query_points.return_value = SimpleNamespace(
            points=[
                SimpleNamespace(
                    id=1,
                    score=0.82,
                    payload={
                        "original_id": "43211503",
                        "class_name": "Notebook computers",
                        "definition": "Portable personal computers.",
                    },
                )
            ]
        )
        return embed_client, qdrant_client, next(iter(config["versions"]))

    async def test_rerank_failure_sets_rerank_degraded_end_to_end(self) -> None:
        embed_client, qdrant_client, version = self._build_clients()
        reranker = MagicMock()
        reranker.rerank.side_effect = RuntimeError("reranker unavailable")

        prepared = prepare_classification(
            embed_client, qdrant_client, "portable laptop", "UNSPSC", version
        )
        with self.assertLogs("app.classifier", level="WARNING") as logs:
            result = complete_classification(
                prepared,
                embed_client,
                qdrant_client,
                top_k=3,
                reranker=reranker,
            )

        self.assertTrue(result["rerank_degraded"])
        self.assertTrue(any("RERANK_FAILED" in line for line in logs.output))

        service = build_classification_service(
            embed_client=embed_client,
            qdrant_client=qdrant_client,
            reranker=reranker,
        )
        outcome = await service.classify(
            query="portable laptop",
            classifier_type="UNSPSC",
            version=version,
            top_k=3,
        )
        self.assertTrue(outcome.rerank_degraded)

    def test_exhausted_outbound_budget_sets_rerank_degraded(self) -> None:
        embed_client, qdrant_client, version = self._build_clients()
        reranker = MagicMock()
        prepared = prepare_classification(
            embed_client, qdrant_client, "portable laptop", "UNSPSC", version
        )

        result = complete_classification(
            prepared,
            embed_client,
            qdrant_client,
            top_k=3,
            reranker=reranker,
            outbound_deadline=time.monotonic() - 1.0,
        )

        reranker.rerank.assert_not_called()
        self.assertTrue(result["rerank_degraded"])

    def test_successful_rerank_and_no_reranker_clear_rerank_degraded(self) -> None:
        embed_client, qdrant_client, version = self._build_clients()
        reranker = MagicMock()
        reranker.rerank.return_value = [0.91]
        prepared = prepare_classification(
            embed_client, qdrant_client, "portable laptop", "UNSPSC", version
        )

        reranked = complete_classification(
            prepared,
            embed_client,
            qdrant_client,
            top_k=3,
            reranker=reranker,
        )
        self.assertFalse(reranked["rerank_degraded"])
        self.assertEqual(reranked["results"][0]["rerank_relevance_score"], 0.91)

        without_reranker = complete_classification(
            prepared,
            embed_client,
            qdrant_client,
            top_k=3,
            reranker=None,
        )
        self.assertFalse(without_reranker["rerank_degraded"])


class WarmBaseExampleCacheTests(unittest.IsolatedAsyncioTestCase):
    async def test_warms_all_standards_and_is_idempotent(self) -> None:
        service = MagicMock()
        service.classify = AsyncMock(
            side_effect=lambda **kwargs: build_classification_outcome(
                results=_sample_results(),
                query=kwargs["query"],
                version_name=kwargs["version"],
            )
        )
        cache = BaseExampleCache()

        await warm_base_example_cache(service, cache)

        self.assertEqual(service.classify.await_count, len(CLASSIFIER_CONFIG))
        for classifier_type, config in CLASSIFIER_CONFIG.items():
            first_version = next(iter(config["versions"]))
            example = normalize_product_description(config["example"])
            key = canonical_base_example_key(
                classifier_type,
                first_version,
                get_default_top_k(classifier_type),
                example,
            )
            assert key is not None
            outcome = cache.get(key)
            self.assertIsNotNone(outcome)
            assert outcome is not None
            self.assertEqual(outcome.query, example)

        await warm_base_example_cache(service, cache)
        self.assertEqual(service.classify.await_count, len(CLASSIFIER_CONFIG))

    async def test_continues_past_single_standard_failure(self) -> None:
        failing_standard = next(iter(CLASSIFIER_CONFIG))

        async def fake_classify(**kwargs: Any):
            if kwargs["classifier_type"] == failing_standard:
                raise RuntimeError("embedder unavailable")
            return build_classification_outcome(
                results=_sample_results(),
                query=kwargs["query"],
                version_name=kwargs["version"],
            )

        service = MagicMock()
        service.classify = AsyncMock(side_effect=fake_classify)
        cache = BaseExampleCache()

        with self.assertLogs("app.classifier_page_delivery", level="WARNING") as logs:
            await warm_base_example_cache(service, cache)

        self.assertEqual(service.classify.await_count, len(CLASSIFIER_CONFIG))
        self.assertTrue(
            any(failing_standard in line for line in logs.output),
        )
        for classifier_type, config in CLASSIFIER_CONFIG.items():
            first_version = next(iter(config["versions"]))
            example = normalize_product_description(config["example"])
            key = canonical_base_example_key(
                classifier_type,
                first_version,
                get_default_top_k(classifier_type),
                example,
            )
            assert key is not None
            if classifier_type == failing_standard:
                self.assertIsNone(cache.get(key))
            else:
                self.assertIsNotNone(cache.get(key))

    async def test_skips_empty_and_rerank_degraded_outcomes(self) -> None:
        standards = list(CLASSIFIER_CONFIG)
        empty_standard = standards[0]
        degraded_standard = standards[1]

        async def fake_classify(**kwargs: Any):
            classifier_type = kwargs["classifier_type"]
            if classifier_type == empty_standard:
                return build_classification_outcome(
                    results=[],
                    query=kwargs["query"],
                    version_name=kwargs["version"],
                )
            if classifier_type == degraded_standard:
                return build_classification_outcome(
                    results=_sample_results(),
                    query=kwargs["query"],
                    version_name=kwargs["version"],
                    rerank_degraded=True,
                )
            return build_classification_outcome(
                results=_sample_results(),
                query=kwargs["query"],
                version_name=kwargs["version"],
            )

        service = MagicMock()
        service.classify = AsyncMock(side_effect=fake_classify)
        cache = BaseExampleCache()

        with self.assertLogs("app.classifier_page_delivery", level="INFO") as logs:
            await warm_base_example_cache(service, cache)

        self.assertTrue(
            any("WARNING" in line and empty_standard in line for line in logs.output)
        )
        self.assertTrue(
            any("WARNING" in line and degraded_standard in line for line in logs.output)
        )
        self.assertTrue(
            any(
                f"warmed={len(CLASSIFIER_CONFIG) - 2} failed=2" in line
                for line in logs.output
            )
        )
        for classifier_type, config in CLASSIFIER_CONFIG.items():
            first_version = next(iter(config["versions"]))
            example = normalize_product_description(config["example"])
            key = canonical_base_example_key(
                classifier_type,
                first_version,
                get_default_top_k(classifier_type),
                example,
            )
            assert key is not None
            if classifier_type in {empty_standard, degraded_standard}:
                self.assertIsNone(cache.get(key))
            else:
                self.assertIsNotNone(cache.get(key))

    async def test_reraises_cancelled_error(self) -> None:
        service = MagicMock()
        service.classify = AsyncMock(side_effect=asyncio.CancelledError)
        cache = BaseExampleCache()

        with self.assertRaises(asyncio.CancelledError):
            await warm_base_example_cache(service, cache)


class LifespanBaseExampleWarmupTests(unittest.IsolatedAsyncioTestCase):
    @patch.object(main, "close_clerk_http_client", new_callable=AsyncMock)
    @patch.object(main, "close_startup_clients", new_callable=AsyncMock)
    @patch.object(main, "initialize_startup_clients", new_callable=AsyncMock)
    @patch.object(main, "ClassificationExecutor")
    @patch.object(main, "warm_base_example_cache", new_callable=AsyncMock)
    async def test_lifespan_starts_warmup_when_clients_present_and_cancels_before_executor_close(
        self,
        warm_cache: AsyncMock,
        executor_class: MagicMock,
        initialize_clients: AsyncMock,
        close_clients: AsyncMock,
        close_clerk_client: AsyncMock,
    ) -> None:
        events: list[str] = []
        started = asyncio.Event()

        async def blocking_warmup(service: Any, cache: Any) -> None:
            started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                events.append("warmup_cancelled")
                raise

        warm_cache.side_effect = blocking_warmup
        clients = main.StartupClients(embed_client=object(), qdrant_client=object())
        initialize_clients.return_value = clients

        executor = MagicMock()

        async def close_executor() -> None:
            events.append("executor_closed")

        executor.close = AsyncMock(side_effect=close_executor)
        executor_class.return_value = executor

        test_app = FastAPI()
        async with main.lifespan(test_app):
            self.assertIsInstance(test_app.state.base_example_cache, BaseExampleCache)
            await asyncio.wait_for(started.wait(), timeout=1.0)
            warm_cache.assert_called_once_with(
                test_app.state.classification_service,
                test_app.state.base_example_cache,
            )

        self.assertEqual(events, ["warmup_cancelled", "executor_closed"])
        close_clients.assert_awaited_once_with(clients)
        close_clerk_client.assert_awaited_once_with()

    @patch.object(main, "close_clerk_http_client", new_callable=AsyncMock)
    @patch.object(main, "close_startup_clients", new_callable=AsyncMock)
    @patch.object(main, "initialize_startup_clients", new_callable=AsyncMock)
    @patch.object(main, "ClassificationExecutor")
    @patch.object(main, "warm_base_example_cache", new_callable=AsyncMock)
    async def test_lifespan_skips_warmup_when_embed_client_is_none(
        self,
        warm_cache: AsyncMock,
        executor_class: MagicMock,
        initialize_clients: AsyncMock,
        close_clients: AsyncMock,
        close_clerk_client: AsyncMock,
    ) -> None:
        clients = main.StartupClients(embed_client=None, qdrant_client=object())
        initialize_clients.return_value = clients
        executor = MagicMock()
        executor.close = AsyncMock()
        executor_class.return_value = executor

        test_app = FastAPI()
        async with main.lifespan(test_app):
            await event_loop_turn()
            self.assertIsInstance(test_app.state.base_example_cache, BaseExampleCache)

        warm_cache.assert_not_called()
        executor.close.assert_awaited_once_with()
        close_clients.assert_awaited_once_with(clients)
        close_clerk_client.assert_awaited_once_with()

    @patch.object(main, "close_clerk_http_client", new_callable=AsyncMock)
    @patch.object(main, "close_startup_clients", new_callable=AsyncMock)
    @patch.object(main, "initialize_startup_clients", new_callable=AsyncMock)
    @patch.object(main, "ClassificationExecutor")
    @patch.object(main, "warm_base_example_cache", new_callable=AsyncMock)
    async def test_lifespan_skips_warmup_when_qdrant_client_is_none(
        self,
        warm_cache: AsyncMock,
        executor_class: MagicMock,
        initialize_clients: AsyncMock,
        close_clients: AsyncMock,
        close_clerk_client: AsyncMock,
    ) -> None:
        clients = main.StartupClients(embed_client=object(), qdrant_client=None)
        initialize_clients.return_value = clients
        executor = MagicMock()
        executor.close = AsyncMock()
        executor_class.return_value = executor

        test_app = FastAPI()
        async with main.lifespan(test_app):
            await event_loop_turn()
            self.assertIsInstance(test_app.state.base_example_cache, BaseExampleCache)

        warm_cache.assert_not_called()
        executor.close.assert_awaited_once_with()
        close_clients.assert_awaited_once_with(clients)
        close_clerk_client.assert_awaited_once_with()

    @patch.object(main, "close_clerk_http_client", new_callable=AsyncMock)
    @patch.object(main, "close_startup_clients", new_callable=AsyncMock)
    @patch.object(main, "initialize_startup_clients", new_callable=AsyncMock)
    @patch.object(main, "ClassificationExecutor")
    @patch.object(main, "warm_base_example_cache", new_callable=AsyncMock)
    async def test_lifespan_handles_already_completed_warmup_task(
        self,
        warm_cache: AsyncMock,
        executor_class: MagicMock,
        initialize_clients: AsyncMock,
        close_clients: AsyncMock,
        close_clerk_client: AsyncMock,
    ) -> None:
        completed = asyncio.Event()

        async def fast_warmup(service: Any, cache: Any) -> None:
            completed.set()

        warm_cache.side_effect = fast_warmup
        clients = main.StartupClients(embed_client=object(), qdrant_client=object())
        initialize_clients.return_value = clients
        executor = MagicMock()
        executor.close = AsyncMock()
        executor_class.return_value = executor

        test_app = FastAPI()
        async with main.lifespan(test_app):
            await asyncio.wait_for(completed.wait(), timeout=1.0)
            await event_loop_turn()

        executor.close.assert_awaited_once_with()
        close_clients.assert_awaited_once_with(clients)
        close_clerk_client.assert_awaited_once_with()

    @patch.object(main, "close_clerk_http_client", new_callable=AsyncMock)
    @patch.object(main, "close_startup_clients", new_callable=AsyncMock)
    @patch.object(main, "initialize_startup_clients", new_callable=AsyncMock)
    @patch.object(main, "ClassificationExecutor")
    @patch.object(main, "warm_base_example_cache", new_callable=AsyncMock)
    async def test_lifespan_logs_warmup_error_and_still_closes_executor_and_clients(
        self,
        warm_cache: AsyncMock,
        executor_class: MagicMock,
        initialize_clients: AsyncMock,
        close_clients: AsyncMock,
        close_clerk_client: AsyncMock,
    ) -> None:
        failed = asyncio.Event()

        async def failing_warmup(service: Any, cache: Any) -> None:
            failed.set()
            raise RuntimeError("warmup boom")

        warm_cache.side_effect = failing_warmup
        clients = main.StartupClients(embed_client=object(), qdrant_client=object())
        initialize_clients.return_value = clients
        executor = MagicMock()
        executor.close = AsyncMock()
        executor_class.return_value = executor

        test_app = FastAPI()
        with self.assertLogs("app.main", level="WARNING") as logs:
            async with main.lifespan(test_app):
                await asyncio.wait_for(failed.wait(), timeout=1.0)
                await event_loop_turn()

        self.assertTrue(any("warmup boom" in line for line in logs.output))
        executor.close.assert_awaited_once_with()
        close_clients.assert_awaited_once_with(clients)
        close_clerk_client.assert_awaited_once_with()

    @patch.object(main, "close_clerk_http_client", new_callable=AsyncMock)
    @patch.object(main, "close_startup_clients", new_callable=AsyncMock)
    @patch.object(main, "initialize_startup_clients", new_callable=AsyncMock)
    @patch.object(main, "ClassificationExecutor")
    @patch.object(main, "warm_base_example_cache", new_callable=AsyncMock)
    async def test_lifespan_drains_warmup_through_outer_cancellation_before_executor_close(
        self,
        warm_cache: AsyncMock,
        executor_class: MagicMock,
        initialize_clients: AsyncMock,
        close_clients: AsyncMock,
        close_clerk_client: AsyncMock,
    ) -> None:
        events: list[str] = []
        started = asyncio.Event()
        cancel_received = asyncio.Event()
        allow_unwind = asyncio.Event()

        async def slow_unwinding_warmup(service: Any, cache: Any) -> None:
            started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                events.append("warmup_cancelled")
                cancel_received.set()
                await allow_unwind.wait()
                events.append("warmup_finished")
                raise

        warm_cache.side_effect = slow_unwinding_warmup
        clients = main.StartupClients(embed_client=object(), qdrant_client=object())
        initialize_clients.return_value = clients

        executor = MagicMock()

        async def close_executor() -> None:
            events.append("executor_closed")

        executor.close = AsyncMock(side_effect=close_executor)
        executor_class.return_value = executor

        test_app = FastAPI()
        lifespan_cm = main.lifespan(test_app)
        await lifespan_cm.__aenter__()
        await asyncio.wait_for(started.wait(), timeout=1.0)

        exit_task = asyncio.create_task(lifespan_cm.__aexit__(None, None, None))
        await asyncio.wait_for(cancel_received.wait(), timeout=1.0)
        exit_task.cancel()
        await event_loop_turn()
        self.assertFalse(exit_task.done())
        self.assertNotIn("executor_closed", events)

        allow_unwind.set()
        with self.assertRaises(asyncio.CancelledError):
            await exit_task

        self.assertEqual(
            events, ["warmup_cancelled", "warmup_finished", "executor_closed"]
        )
        close_clients.assert_awaited_once_with(clients)
        close_clerk_client.assert_awaited_once_with()


if __name__ == "__main__":
    unittest.main()
