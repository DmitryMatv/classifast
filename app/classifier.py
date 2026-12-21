import ast
import logging
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional

from fastapi import HTTPException
from qdrant_client import QdrantClient, models

from .cache_profiles import CLASSIFICATION_RESULT, add_vary, build_cache_headers
from .classifier_config import CLASSIFIER_CONFIG
from .dependencies import is_hierarchy_path_definition
from .embedder import OpenRouterEmbedder
from .id_lookup import (
    ORIGINAL_ID_FIELD,
    ORIGINAL_ID_NORMALIZED_FIELD,
    ORIGINAL_ID_NORMALIZED_KEY_FIELD,
    ORIGINAL_ID_NORMALIZED_REVERSED_FIELD,
    compact_original_id,
    is_code_shaped,
    normalize_original_id_for_lookup,
    reverse_normalized_id,
)
from .reranker import OpenRouterReranker

logger = logging.getLogger(__name__)

SEARCH_SANITIZE_PATTERN = re.compile(
    r"[^\w\s\-\.\,\:\;\(\)\{\}\[\]\/\'\"\&\%\#\+\=\!\@]+"
)
WHITESPACE_PATTERN = re.compile(r"\s+")
PURE_NUMERIC_CODE_PATTERN = re.compile(r"^[\d\s\.\-]+$")
REPEATED_URL_ENCODING_PATTERN = re.compile(r"(?:%25){3,}|%25(?:25){2,}")
HEX_SEQUENCE_PATTERN = re.compile(
    r"(?<![0-9A-Za-z])(?:0[xX])?(?=[0-9A-Fa-f]*[A-Fa-f])(?=[0-9A-Fa-f]*\d)[0-9A-Fa-f]{4,}(?![0-9A-Za-z])"
)
HEX_LETTER_PATTERN = re.compile(r"[A-Fa-f]")
DIGIT_PATTERN = re.compile(r"\d")
MIN_ENCODED_GARBAGE_LENGTH = 32
ALLOWED_QUERY_PATTERN = re.compile(
    r"^[\w\s\-\.\,\:\;\(\)\[\]\{\}\/\\\&\@\#\%\+\=\*\?\!\~\`\'\"\<\>\u00A0-\uFFFF]+$"
)
DEFAULT_RERANK_CANDIDATE_LIMIT = 50
DEFAULT_OUTBOUND_BUDGET_SECONDS = 60.0
MIN_RERANK_BUDGET_SECONDS = 2.0


def outbound_budget_seconds() -> float:
    """Total wall-clock budget for outbound embedding + rerank calls."""
    raw = os.getenv(
        "CLASSIFICATION_OUTBOUND_BUDGET_SECONDS",
        str(DEFAULT_OUTBOUND_BUDGET_SECONDS),
    )
    try:
        budget = float(raw)
    except ValueError:
        logger.warning(
            "Invalid CLASSIFICATION_OUTBOUND_BUDGET_SECONDS %r; using default", raw
        )
        return DEFAULT_OUTBOUND_BUDGET_SECONDS
    return budget if budget > 0 else DEFAULT_OUTBOUND_BUDGET_SECONDS


# ===== Input Sanitization =====


def _sanitize_search_query(query: str) -> str:
    query = SEARCH_SANITIZE_PATTERN.sub(" ", query)
    return WHITESPACE_PATTERN.sub(" ", query).strip()


def _validate_query_length(query: str) -> None:
    if len(query) > 4000:
        raise HTTPException(
            status_code=400, detail="Query too long (max 4000 characters)"
        )

    if len(query) < 2:
        raise HTTPException(
            status_code=400, detail="Query too short (min 2 characters)"
        )


def _is_pure_numeric_code(query: str) -> bool:
    return bool(PURE_NUMERIC_CODE_PATTERN.match(query))


def _reject_suspicious_encoding(query: str, is_pure_numeric: bool) -> None:
    if REPEATED_URL_ENCODING_PATTERN.search(query):
        raise HTTPException(
            status_code=400,
            detail="Query contains suspicious URL encoding patterns",
        )

    if is_pure_numeric:
        return

    hex_sequences = HEX_SEQUENCE_PATTERN.findall(query)
    if len(hex_sequences) >= 10:
        raise HTTPException(
            status_code=400,
            detail="Query contains suspicious hex encoding patterns",
        )

    hex_letters = len(HEX_LETTER_PATTERN.findall(query))
    has_digits = bool(DIGIT_PATTERN.search(query))
    non_space_chars = len(WHITESPACE_PATTERN.sub("", query))
    if (
        has_digits
        and non_space_chars >= MIN_ENCODED_GARBAGE_LENGTH
        and hex_letters / non_space_chars > 0.7
    ):
        raise HTTPException(
            status_code=400,
            detail="Query appears to be encoded garbage",
        )


def _collapse_query_whitespace(query: str) -> str:
    return WHITESPACE_PATTERN.sub(" ", query)


def _validate_allowed_query_characters(query: str) -> None:
    if not ALLOWED_QUERY_PATTERN.match(query):
        raise HTTPException(
            status_code=400,
            detail="Query contains invalid characters. Please use standard text characters only.",
        )


def sanitize_query_text(query: str, for_search: bool = False) -> str:
    """
    Sanitize query text to prevent malicious input.

    Args:
        query: Raw query string
        for_search: If True, returns simplified sanitization for exact text search

    Returns:
        Sanitized query string

    Raises:
        HTTPException: If query contains invalid content
    """
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    query = query.strip().rstrip("/")

    if for_search:
        return _sanitize_search_query(query)

    _validate_query_length(query)
    is_pure_numeric = _is_pure_numeric_code(query)
    _reject_suspicious_encoding(query, is_pure_numeric)
    query = _collapse_query_whitespace(query)
    _validate_allowed_query_characters(query)

    return query.strip()


def _embedding_dimension_mismatch(
    embedding_vector: list[float],
    embed_dims: Optional[int],
) -> bool:
    return embed_dims is not None and len(embedding_vector) != embed_dims


class QueryFormat(Enum):
    LEGACY = "legacy"
    INPUT_FIRST = "input_first"


def build_query_embedding_text(query: str, instruction: Optional[str]) -> str:
    """Format a Qwen3 embedding query with its task instruction.

    Qwen3-Embedding is trained on ``Instruct: {task}\nQuery:{query}``. An
    expanded query keeps its description inside the ``Query:`` part.
    """
    instruction_text = instruction.strip() if instruction else ""
    if not instruction_text:
        return query
    return f"Instruct: {instruction_text}\nQuery:{query}"


def build_rerank_query_text(
    query: str,
    instruction: Optional[str],
    query_format: QueryFormat = QueryFormat.LEGACY,
) -> str:
    """Format an instruction-following reranker query.

    Voyage rerank-3-lite supports natural-language instructions in the query
    field. Its documented format places the instruction before a labelled
    query, rather than treating the instruction as a suffix to the query.
    """
    instruction_text = instruction.strip() if instruction else ""
    if not instruction_text:
        return query
    if query_format is QueryFormat.INPUT_FIRST:
        return f"{query}\n\n{instruction_text}"
    return f"{instruction_text}\nQuery: {query}"


def get_embedding(
    embed_client: OpenRouterEmbedder,
    model_name: str,
    text: str,
    embed_dims: Optional[int] = None,
    max_seconds: Optional[float] = None,
) -> list[float]:
    """
    Generate a single embedding for text through OpenRouter.

    Args:
        embed_client: The OpenRouter embeddings client
        model_name: The embedding model name
        text: Text to embed
        embed_dims: Expected embedding dimensions
        max_seconds: Optional wall-clock budget across embedding retries

    Returns:
        Embedding vector as list of floats

    Raises:
        HTTPException: If embedding generation fails
    """
    start_time = time.perf_counter()

    try:
        logger.debug(
            "Generating embedding: model=%s, dims=%s",
            model_name,
            embed_dims,
        )
        embedding_vector = embed_client.embed(
            text,
            model=model_name,
            dimensions=embed_dims,
            max_seconds=max_seconds,
        )

        if _embedding_dimension_mismatch(embedding_vector, embed_dims):
            raise RuntimeError(
                f"Embedding dimension mismatch: expected {embed_dims}, got {len(embedding_vector)}"
            )

        return embedding_vector

    except Exception as e:
        elapsed = time.perf_counter() - start_time
        logger.error("Embedding generation failed: %s (%.3fs elapsed)", e, elapsed)
        raise HTTPException(
            status_code=500, detail="Failed to generate embedding for classification"
        )


# ===== Search Functions =====


def _point_result(point: Any, score: float) -> dict[str, Any]:
    return {"score": score, "payload": point.payload, "id": point.id}


def _scroll_points(scroll_result: Any) -> list[Any]:
    if isinstance(scroll_result, tuple):
        return list(scroll_result[0])
    return []


def perform_semantic_search(
    qdrant_client: QdrantClient,
    collection_name: str,
    query_embedding: list[float],
    top_k: int = 10,
    has_quantization: bool = False,
    search_exact: bool = False,
) -> list[dict[str, Any]]:
    """
    Perform semantic search using embedding vector.

    Args:
        qdrant_client: The Qdrant client instance
        collection_name: The name of the Qdrant collection
        query_embedding: Query embedding vector
        top_k: Maximum number of results to return
        has_quantization: Whether collection has quantization enabled
        search_exact: Whether to search without approximation

    Returns:
        List of semantic search results with confidence scores
    """
    start_time = time.perf_counter()

    try:
        # Prepare search parameters
        search_params = models.SearchParams(
            hnsw_ef=256,  # Default is 128, higher ef improves recall
            exact=search_exact,
        )

        # For quantized collections, add quantization search params
        if has_quantization:
            search_params.quantization = models.QuantizationSearchParams(
                ignore=False,
                rescore=True,
                oversampling=3.0,
            )

        query_start = time.perf_counter()
        search_result = qdrant_client.query_points(
            collection_name=collection_name,
            query=query_embedding,
            query_filter=None,
            limit=top_k,
            with_payload=True,
            with_vectors=False,
            search_params=search_params,
        )
        query_duration = time.perf_counter() - query_start
        logger.debug(
            "Qdrant semantic search: %.3fs, collection=%s, top_k=%d, exact=%s, found=%d results",
            query_duration,
            collection_name,
            top_k,
            search_exact,
            len(search_result.points),
        )

        return [_point_result(hit, hit.score) for hit in search_result.points]

    except Exception as e:
        elapsed = time.perf_counter() - start_time
        logger.error("Semantic search failed: %s (%.3fs elapsed)", e, elapsed)
        raise HTTPException(
            status_code=500, detail="Semantic search failed. Please try again."
        )


def perform_exact_id_search(
    qdrant_client: QdrantClient,
    collection_name: str,
    query_text: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Look up codes whose normalized ID equals the normalized query.

    Args:
        qdrant_client: The Qdrant client instance
        collection_name: The name of the Qdrant collection
        query_text: Query text to match against original_id

    Returns:
        (exact, same_node): exact matches ignore only case and separators
        (score=1.0); same-node matches differ only by stripped padding zeros,
        e.g. "43" and "43000000" (score=0.90).
    """
    compact_query = compact_original_id(query_text)
    if not compact_query or not is_code_shaped(query_text):
        return [], []
    # Restoring a dropped leading zero changes the key of nine-digit CPV codes
    # ("3111000-2" vs "03111000-2"), so probe both forms.
    lookup_keys = sorted(
        {
            normalize_original_id_for_lookup(compact_query),
            normalize_original_id_for_lookup("0" + compact_query),
        }
    )

    try:
        id_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key=ORIGINAL_ID_NORMALIZED_KEY_FIELD,
                    match=models.MatchAny(any=lookup_keys),
                )
            ]
        )

        # Page through the whole key bucket: an exact match can sit past the
        # first page when several codes differ only by padding zeros.
        points: list[Any] = []
        offset = None
        while True:
            page, offset = qdrant_client.scroll(
                collection_name=collection_name,
                scroll_filter=id_filter,
                limit=100,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            points.extend(page)
            if offset is None:
                break
    except Exception as e:
        logger.warning("Exact ID search failed: %s", e)
        return [], []

    query_core = compact_query.lstrip("0")
    query_leading_zeros = len(compact_query) - len(query_core)
    exact_results = []
    same_node_results = []
    for point in points:
        original_id = (point.payload or {}).get(ORIGINAL_ID_FIELD, "")
        compact_id = compact_original_id(original_id)
        stored_core = compact_id.lstrip("0")
        if compact_id == compact_query:
            exact_results.append(_point_result(point, 1.0))
        # The key strips zeros at both ends, so "1000" shares a key with "01"
        # and "10". A same-node code keeps every zero the user typed: it may
        # add trailing padding ("43" -> "43000000") or leading zeros the user
        # dropped ("101" -> "0101"), but "01" is not "10000000".
        elif (
            stored_core.startswith(query_core)
            and len(compact_id) - len(stored_core) >= query_leading_zeros
        ):
            same_node_results.append(_point_result(point, 0.90))
    # Matches share one score; show them in ascending code order.
    return _by_code(exact_results), _by_code(same_node_results)


def _by_code(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        results,
        key=lambda result: compact_original_id(
            (result["payload"] or {}).get(ORIGINAL_ID_FIELD, "")
        ),
    )


def perform_partial_id_search(
    qdrant_client: QdrantClient,
    collection_name: str,
    normalized_query: str,
) -> list[dict[str, Any]]:
    """
    Perform partial match search on original_id field.
    Only called when exact ID match returns no results.

    Args:
        qdrant_client: The Qdrant client instance
        collection_name: The name of the Qdrant collection
        normalized_query: Normalized query (dots, spaces, dashes, leading/trailing zeros removed)

    Returns:
        Partial match results with score=0.90, prefix matches before
        suffix matches, each in ascending code order
    """
    try:
        partial_filter = models.Filter(
            should=[
                models.FieldCondition(
                    key=ORIGINAL_ID_NORMALIZED_FIELD,
                    match=models.MatchText(text=normalized_query),
                ),
                models.FieldCondition(
                    key=ORIGINAL_ID_NORMALIZED_REVERSED_FIELD,
                    match=models.MatchText(
                        text=reverse_normalized_id(normalized_query)
                    ),
                ),
            ]
        )

        scroll_result = qdrant_client.scroll(
            collection_name=collection_name,
            scroll_filter=partial_filter,
            limit=100,
            with_payload=True,
            with_vectors=False,
        )

        partial_results = []
        seen_ids = set()
        for point in _scroll_points(scroll_result):
            if point.payload:
                if point.id in seen_ids:
                    continue

                original_id_value = point.payload.get(ORIGINAL_ID_FIELD, "")
                raw_normalized_id = point.payload.get(ORIGINAL_ID_NORMALIZED_FIELD)
                normalized_original_id = (
                    str(raw_normalized_id)
                    if raw_normalized_id is not None
                    else normalize_original_id_for_lookup(original_id_value)
                )
                is_prefix = normalized_original_id.startswith(normalized_query)
                if is_prefix or normalized_original_id.endswith(normalized_query):
                    # Qdrant filters return arbitrary order: rank hierarchy
                    # (prefix) matches first, then ascending codes, which
                    # puts each zero-padded parent before its children.
                    order_key = (not is_prefix, compact_original_id(original_id_value))
                    partial_results.append((order_key, _point_result(point, 0.90)))
                    seen_ids.add(point.id)

        partial_results.sort(key=lambda item: item[0])
        return [result for _, result in partial_results]

    except Exception as e:
        logger.warning("Partial ID search failed: %s", e)
        return []


# ===== Cache Control Helpers =====


def get_classification_cache_headers() -> dict[str, str]:
    """Generate Cloudflare-friendly Cache-Control headers for classification responses.

    Returns:
        Dictionary with Cache-Control and Vary headers
    """
    headers = build_cache_headers(CLASSIFICATION_RESULT)
    add_vary(headers, "Accept-Encoding")
    return headers


def _split_rerank_candidates(
    candidates: list[dict[str, Any]],
    rerank_top_n: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    candidates_to_rerank = candidates[: min(rerank_top_n, len(candidates))]
    remaining_candidates = candidates[len(candidates_to_rerank) :]
    return candidates_to_rerank, remaining_candidates


def _payload_synonyms(payload: dict[str, Any], class_name: str) -> list[str]:
    """Return synonyms other than the class name.

    ETIM payloads store synonyms as the string form of a Python list.
    """
    raw = payload.get("synonyms")
    if isinstance(raw, str):
        try:
            raw = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            return []
    if not isinstance(raw, (list, tuple)):
        return []
    excluded = class_name.casefold()
    synonyms = []
    for synonym in raw:
        text = str(synonym).strip()
        if text and text.casefold() != excluded and text not in synonyms:
            synonyms.append(text)
    return synonyms


def _build_hierarchy_ancestor_path(hierarchy: list[Any] | tuple[Any, ...]) -> str:
    """Build a ' > '-joined ancestor title path from level >= 2 hierarchy entries."""
    if len(hierarchy) <= 1:
        return ""

    ancestors: list[str] = []
    for step in hierarchy[:-1]:
        if not isinstance(step, dict):
            continue
        try:
            level = int(step.get("level", 0))
        except (TypeError, ValueError):
            continue
        if level < 2:
            continue
        title = str(step.get("title", "")).strip()
        if title and (not ancestors or ancestors[-1] != title):
            ancestors.append(title)
    return " > ".join(ancestors)


def _default_rerank_document(candidate: dict[str, Any]) -> str:
    payload = candidate.get("payload", {})
    class_name = payload.get("class_name", "")
    definition = payload.get("definition", "")

    if not class_name:
        return definition or ""

    parts = [class_name]
    if group := payload.get("parent_group_name"):
        parts.append(f"Group: {group}")
    if synonyms := _payload_synonyms(payload, class_name):
        parts.append(f"Also known as: {'; '.join(synonyms)}")
    hierarchy = payload.get("hierarchy")
    if isinstance(hierarchy, (list, tuple)):
        if definition and is_hierarchy_path_definition(definition, hierarchy):
            parts.append(f"Hierarchy: {definition}")
        else:
            if ancestor_path := _build_hierarchy_ancestor_path(hierarchy):
                parts.append(f"Hierarchy: {ancestor_path}")
            if definition:
                parts.append(f"Definition: {definition}")
    elif definition:
        # EMDN stores the ancestor path in ``definition`` and sets ``hierarchy``.
        label = "Hierarchy" if "hierarchy" in payload else "Definition"
        parts.append(f"{label}: {definition}")
    return " - ".join(parts)


def _build_rerank_documents(
    candidates: list[dict[str, Any]],
    document_builder: Optional[Callable[[dict[str, Any]], str]],
) -> list[str]:
    builder = document_builder or _default_rerank_document
    return [builder(candidate) for candidate in candidates]


def _copy_with_rerank_score(
    candidate: dict[str, Any],
    score: float,
) -> dict[str, Any]:
    candidate_copy = candidate.copy()
    candidate_copy["rerank_relevance_score"] = score
    return candidate_copy


def _zero_score_candidates(
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return [_copy_with_rerank_score(candidate, 0.0) for candidate in candidates]


def _copy_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [candidate.copy() for candidate in candidates]


def _sort_by_score_desc(
    results: list[dict[str, Any]],
    top_k: int,
) -> list[dict[str, Any]]:
    return sorted(results, key=lambda x: x.get("score", 0), reverse=True)[:top_k]


def _apply_rerank_scores(
    candidates: list[dict[str, Any]],
    scores: list[float],
) -> list[dict[str, Any]]:
    if len(scores) != len(candidates):
        raise RuntimeError("Reranker score count does not match candidate count")
    return [
        _copy_with_rerank_score(candidate, round(score, 4))
        for candidate, score in zip(candidates, scores)
    ]


def _log_rerank_complete(
    reranked_candidates: list[dict[str, Any]],
    document_count: int,
) -> None:
    if not reranked_candidates:
        return

    logger.info(
        "RERANK_COMPLETE: Top result=%s score=%.2f (reranked %d docs)",
        reranked_candidates[0].get("payload", {}).get("original_id", "N/A"),
        reranked_candidates[0].get("rerank_relevance_score", 0) * 100,
        document_count,
    )


def rerank_candidates(
    reranker: OpenRouterReranker,
    query: str,
    candidates: list[dict[str, Any]],
    top_k: int = 5,
    rerank_top_n: int = 15,
    document_builder: Optional[Callable[[dict[str, Any]], str]] = None,
    rerank_instruction: Optional[str] = None,
    timeout_seconds: Optional[float] = None,
    query_format: QueryFormat = QueryFormat.LEGACY,
) -> list[dict[str, Any]]:
    """Rerank semantic search results using OpenRouter reranking.

    Args:
        reranker: Initialized OpenRouter reranker
        query: The search query text
        candidates: List of candidate matches from semantic search
        top_k: Number of top results to return after reranking
        rerank_top_n: Number of candidates to send to OpenRouter
        document_builder: Optional callback to build document text from a candidate.
            Receives the full candidate dict and returns a string.
            If None, uses class_name + definition from payload.
        rerank_instruction: Optional reranker instruction to wrap around the query.
        timeout_seconds: Optional wall-clock budget for the rerank call.

    Returns:
        List of reranked candidates with rerank_relevance_score field.
        Falls back to original candidates if API fails.
    """
    if not candidates or not reranker:
        return candidates

    candidates_to_rerank, remaining_candidates = _split_rerank_candidates(
        candidates, rerank_top_n
    )
    documents = _build_rerank_documents(candidates_to_rerank, document_builder)
    rerank_query = build_rerank_query_text(query, rerank_instruction, query_format)

    try:
        logger.info(
            "RERANK: OpenRouter reranking %d candidates for query='%s'",
            len(documents),
            query[:50],
        )

        scores = reranker.rerank(
            rerank_query, documents, timeout_seconds=timeout_seconds
        )
        reranked_candidates = _apply_rerank_scores(candidates_to_rerank, scores)
        reranked_candidates.sort(
            key=lambda candidate: candidate["rerank_relevance_score"], reverse=True
        )
        _log_rerank_complete(reranked_candidates, len(documents))

    except Exception as e:
        logger.warning(
            "RERANK_FAILED: OpenRouter reranking failed: %s, using semantic search scores",
            e,
        )
        return _copy_candidates(candidates[:top_k])

    reranked_candidates.extend(_zero_score_candidates(remaining_candidates))

    return reranked_candidates[:top_k]


# ===== Classification Function =====


@dataclass(frozen=True)
class _ClassificationContext:
    config: dict[str, Any]
    version_name: str
    version_config: dict[str, Any]
    collection_name: str
    embed_model_name: str
    normalized_query: str
    classifier_type: str


@dataclass(frozen=True)
class PreparedClassification:
    context: _ClassificationContext
    exact_results: list[dict[str, Any]]
    same_node_results: list[dict[str, Any]]
    exact_ms: float

    def exact_outcome(self, top_k: int) -> Optional[dict[str, Any]]:
        if not self.exact_results:
            return None
        logger.info(
            "ID_SEARCH: exact=%d partial=0 exact_ms=%.2f partial_ms=0.00",
            len(self.exact_results),
            self.exact_ms,
        )
        logger.info(
            "ID_SEARCH_SHORTCUT: classifier=%s query='%s' matches=%d",
            self.context.classifier_type,
            self.context.normalized_query,
            len(self.exact_results),
        )
        return _classification_response(
            self.context,
            _prepare_exact_id_shortcut_results(self.exact_results, top_k),
        )


def validate_and_prepare_classification(
    classifier_type: str,
    version: Optional[str] = None,
) -> dict[str, Any]:
    """
    Validate classifier type and version, return configuration.

    Args:
        classifier_type: The classification standard (e.g., 'unspsc', 'etim')
        version: Optional specific version to use

    Returns:
        Dictionary with configuration details

    Raises:
        HTTPException: If classifier or version is invalid
    """
    config = CLASSIFIER_CONFIG.get(classifier_type.upper())
    if not config:
        raise HTTPException(
            status_code=404, detail=f"Classifier '{classifier_type}' not found"
        )

    versions = config["versions"]
    if version:
        if version not in versions:
            raise HTTPException(
                status_code=404,
                detail=f"Version '{version}' for classifier '{classifier_type}' not found",
            )
        version_name = version
    else:
        version_name = next(iter(versions.keys())) if versions else ""

    version_config = versions[version_name]

    return {
        "config": config,
        "version_name": version_name,
        "version_config": version_config,
        "collection_name": version_config["collection_name"],
        "embed_model_name": config["embed_model_name"],
    }


def _prepare_classification_context(
    embed_client: OpenRouterEmbedder,
    qdrant_client: QdrantClient,
    query: str,
    classifier_type: str,
    version: Optional[str],
) -> _ClassificationContext:
    try:
        validation_result = validate_and_prepare_classification(
            classifier_type, version
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Validation failed for '%s': %s", classifier_type, e)
        raise HTTPException(status_code=500, detail="Invalid classifier configuration")

    if not embed_client or not qdrant_client:
        raise HTTPException(
            status_code=503,
            detail="Backend services not available. Please check server logs.",
        )

    try:
        normalized_query = sanitize_query_text(query)
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Query validation failed: %s", e)
        raise HTTPException(status_code=400, detail="Invalid query format")

    logger.info(
        "CLASSIFICATION_QUERY: classifier=%s query='%s'",
        classifier_type,
        normalized_query,
    )

    return _ClassificationContext(
        config=validation_result["config"],
        version_name=validation_result["version_name"],
        version_config=validation_result["version_config"],
        collection_name=validation_result["collection_name"],
        embed_model_name=validation_result["embed_model_name"],
        normalized_query=normalized_query,
        classifier_type=classifier_type,
    )


def _classification_response(
    context: _ClassificationContext,
    results: list[dict[str, Any]],
    *,
    rerank_degraded: bool = False,
) -> dict[str, Any]:
    return {
        "results": results,
        "collection_name": context.collection_name,
        "version_name": context.version_name,
        "version_config": context.version_config,
        "config": context.config,
        "query": context.normalized_query,
        "rerank_degraded": rerank_degraded,
    }


def _collection_has_quantization(
    collection_name: str,
    quantization_cache: Optional[dict[str, bool]],
) -> bool:
    if not quantization_cache:
        return False
    return quantization_cache.get(collection_name, False)


def _should_use_exact_qdrant_search(classifier_type: str) -> bool:
    return classifier_type.upper() != "UNSPSC"


def _timed_exact_id_search(
    qdrant_client: QdrantClient,
    collection_name: str,
    normalized_query: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
    exact_start = time.perf_counter()
    exact_results, same_node_results = perform_exact_id_search(
        qdrant_client=qdrant_client,
        collection_name=collection_name,
        query_text=normalized_query,
    )
    exact_ms = (time.perf_counter() - exact_start) * 1000
    return exact_results, same_node_results, exact_ms


def _timed_partial_id_search(
    qdrant_client: QdrantClient,
    collection_name: str,
    normalized_query: str,
) -> tuple[list[dict[str, Any]], float]:
    normalized_id_query = normalize_original_id_for_lookup(normalized_query)
    if not is_code_shaped(normalized_query) or len(normalized_id_query) < 2:
        return [], 0.0

    partial_start = time.perf_counter()
    partial_results = perform_partial_id_search(
        qdrant_client=qdrant_client,
        collection_name=collection_name,
        normalized_query=normalized_id_query,
    )
    partial_ms = (time.perf_counter() - partial_start) * 1000
    return partial_results, partial_ms


def _prepare_exact_id_shortcut_results(
    exact_results: list[dict[str, Any]],
    top_k: int,
) -> list[dict[str, Any]]:
    classification_results = _sort_by_score_desc(exact_results, top_k)
    for result in classification_results:
        result["rerank_relevance_score"] = 0.0
    return classification_results


def _run_semantic_classification_search(
    embed_client: OpenRouterEmbedder,
    qdrant_client: QdrantClient,
    context: _ClassificationContext,
    top_k: int,
    has_quantization: bool,
    search_exact: bool,
    embed_max_seconds: Optional[float] = None,
    semantic_query: Optional[str] = None,
) -> list[dict[str, Any]]:
    embedding_text = build_query_embedding_text(
        semantic_query or context.normalized_query,
        context.config.get("query_instruction"),
    )
    query_embedding = get_embedding(
        embed_client=embed_client,
        model_name=context.embed_model_name,
        text=embedding_text,
        embed_dims=context.config.get("embed_dims"),
        max_seconds=embed_max_seconds,
    )

    return perform_semantic_search(
        qdrant_client=qdrant_client,
        collection_name=context.collection_name,
        query_embedding=query_embedding,
        top_k=top_k,
        has_quantization=has_quantization,
        search_exact=search_exact,
    )


def _exclude_id_match_results(
    semantic_results: list[dict[str, Any]],
    id_match_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    match_ids = {r.get("id") for r in id_match_results if r.get("id") is not None}
    return [r for r in semantic_results if r.get("id") not in match_ids]


def _semantic_retrieve_limit(
    top_k: int, reranking_enabled: bool, candidate_limit: int
) -> int:
    if not reranking_enabled:
        return top_k
    return max(top_k, candidate_limit)


def _rank_semantic_results_with_status(
    reranker: Optional[OpenRouterReranker],
    normalized_query: str,
    filtered_semantic: list[dict[str, Any]],
    id_match_results: list[dict[str, Any]],
    top_k: int,
    rerank_top_n: int,
    rerank_instruction: Optional[str],
    deadline: Optional[float] = None,
    query_format: QueryFormat = QueryFormat.LEGACY,
) -> tuple[list[dict[str, Any]], bool]:
    if reranker is not None and not id_match_results and filtered_semantic:
        remaining_seconds: Optional[float] = None
        if deadline is not None:
            remaining_seconds = deadline - time.monotonic()
            if remaining_seconds < MIN_RERANK_BUDGET_SECONDS:
                logger.warning(
                    "RERANK_STATUS: Skipped - outbound budget exhausted (%.2fs left)",
                    max(0.0, remaining_seconds),
                )
                return _zero_score_candidates(filtered_semantic[:top_k]), True
        logger.info(
            "RERANK_STATUS: Using OpenRouter for %d semantic candidates",
            len(filtered_semantic),
        )
        reranked_semantic = rerank_candidates(
            reranker=reranker,
            query=normalized_query,
            candidates=filtered_semantic,
            top_k=top_k,
            rerank_top_n=rerank_top_n,
            rerank_instruction=rerank_instruction,
            timeout_seconds=remaining_seconds,
            query_format=query_format,
        )
        rerank_degraded = not any(
            "rerank_relevance_score" in item for item in reranked_semantic
        )
        for result in reranked_semantic:
            if "rerank_relevance_score" in result:
                result["score"] = result["rerank_relevance_score"]
        return reranked_semantic, rerank_degraded

    if id_match_results:
        logger.info("RERANK_STATUS: Skipped - ID matches present")
    elif not reranker:
        logger.info("RERANK_STATUS: Skipped - OpenRouter reranker not available")

    return _zero_score_candidates(filtered_semantic[:top_k]), False


def _rank_semantic_results(
    reranker: Optional[OpenRouterReranker],
    normalized_query: str,
    filtered_semantic: list[dict[str, Any]],
    id_match_results: list[dict[str, Any]],
    top_k: int,
    rerank_top_n: int,
    rerank_instruction: Optional[str],
    deadline: Optional[float] = None,
    query_format: QueryFormat = QueryFormat.LEGACY,
) -> list[dict[str, Any]]:
    ranked_semantic, _ = _rank_semantic_results_with_status(
        reranker=reranker,
        normalized_query=normalized_query,
        filtered_semantic=filtered_semantic,
        id_match_results=id_match_results,
        top_k=top_k,
        rerank_top_n=rerank_top_n,
        rerank_instruction=rerank_instruction,
        deadline=deadline,
        query_format=query_format,
    )
    return ranked_semantic


def _merge_classification_results(
    id_match_results: list[dict[str, Any]],
    semantic_results: list[dict[str, Any]],
    top_k: int,
) -> list[dict[str, Any]]:
    return _sort_by_score_desc(id_match_results + semantic_results, top_k)


def prepare_classification(
    embed_client: OpenRouterEmbedder,
    qdrant_client: QdrantClient,
    query: str,
    classifier_type: str,
    version: Optional[str] = None,
) -> PreparedClassification:
    context = _prepare_classification_context(
        embed_client, qdrant_client, query, classifier_type, version
    )
    try:
        exact_results, same_node_results, exact_ms = _timed_exact_id_search(
            qdrant_client, context.collection_name, context.normalized_query
        )
        return PreparedClassification(
            context, exact_results, same_node_results, exact_ms
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Classification error for '%s'", context.classifier_type)
        raise HTTPException(status_code=500, detail="Error processing request") from exc


def complete_classification(
    prepared: PreparedClassification,
    embed_client: OpenRouterEmbedder,
    qdrant_client: QdrantClient,
    top_k: int = 3,
    quantization_cache: Optional[dict[str, bool]] = None,
    reranker: Optional[OpenRouterReranker] = None,
    semantic_query: Optional[str] = None,
    query_format: QueryFormat = QueryFormat.LEGACY,
    outbound_deadline: Optional[float] = None,
) -> dict[str, Any]:
    exact_outcome = prepared.exact_outcome(top_k)
    if exact_outcome is not None:
        return exact_outcome

    context = prepared.context
    if outbound_deadline is None:
        outbound_deadline = time.monotonic() + outbound_budget_seconds()

    try:
        has_quantization = _collection_has_quantization(
            context.collection_name, quantization_cache
        )
        search_exact = _should_use_exact_qdrant_search(context.classifier_type)
        prefix_results, partial_ms = _timed_partial_id_search(
            qdrant_client, context.collection_name, context.normalized_query
        )
        partial_results = prepared.same_node_results + _exclude_id_match_results(
            prefix_results, prepared.same_node_results
        )
        logger.info(
            "ID_SEARCH: exact=%d partial=%d exact_ms=%.2f partial_ms=%.2f",
            0,
            len(partial_results),
            prepared.exact_ms,
            partial_ms,
        )

        reranking_enabled = reranker is not None and not partial_results
        semantic_retrieve_limit = _semantic_retrieve_limit(
            top_k,
            reranking_enabled,
            context.config.get(
                "rerank_candidate_limit", DEFAULT_RERANK_CANDIDATE_LIMIT
            ),
        )

        logger.info(
            "SEMANTIC_SEARCH: Fetching top %d candidates (reranking=%s, id_matches=%d)",
            semantic_retrieve_limit,
            "enabled" if reranking_enabled else "disabled",
            len(partial_results),
        )
        semantic_results = _run_semantic_classification_search(
            embed_client=embed_client,
            qdrant_client=qdrant_client,
            context=context,
            top_k=semantic_retrieve_limit,
            has_quantization=has_quantization,
            search_exact=search_exact,
            embed_max_seconds=outbound_deadline - time.monotonic(),
            semantic_query=semantic_query,
        )
        filtered_semantic = _exclude_id_match_results(semantic_results, partial_results)
        ranked_semantic, rerank_degraded = _rank_semantic_results_with_status(
            reranker,
            semantic_query or context.normalized_query,
            filtered_semantic,
            partial_results,
            top_k,
            semantic_retrieve_limit,
            context.config.get(
                "rerank_instruction",
                context.config.get("query_instruction"),
            ),
            deadline=outbound_deadline,
            query_format=query_format,
        )
        classification_results = _merge_classification_results(
            partial_results, ranked_semantic, top_k
        )

        return _classification_response(
            context,
            classification_results,
            rerank_degraded=rerank_degraded,
        )

    except HTTPException:
        raise
    except Exception:
        logger.exception("Classification error for '%s'", context.classifier_type)
        raise HTTPException(status_code=500, detail="Error processing request")


def perform_classification(
    embed_client: OpenRouterEmbedder,
    qdrant_client: QdrantClient,
    query: str,
    classifier_type: str,
    version: Optional[str] = None,
    top_k: int = 3,
    quantization_cache: Optional[dict[str, bool]] = None,
    reranker: Optional[OpenRouterReranker] = None,
    semantic_query: Optional[str] = None,
) -> dict[str, Any]:
    outbound_deadline = time.monotonic() + outbound_budget_seconds()
    prepared = prepare_classification(
        embed_client, qdrant_client, query, classifier_type, version
    )
    return complete_classification(
        prepared,
        embed_client,
        qdrant_client,
        top_k=top_k,
        quantization_cache=quantization_cache,
        reranker=reranker,
        semantic_query=semantic_query,
        outbound_deadline=outbound_deadline,
    )
