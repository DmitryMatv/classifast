import asyncio
import threading
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from fastapi import FastAPI
from starlette.requests import Request

from app import main
from app.classification_executor import ClassificationExecutor, ClassificationQueueFull
from app.classifier import complete_classification, prepare_classification
from app.classifier_config import CLASSIFIER_CONFIG
from app.classifier_page_delivery import (
    BaseExampleCache,
    canonical_base_example_key,
    get_default_top_k,
    maybe_seed_classifier_page_results,
    normalize_product_description,
)
from tests.helpers import (
    build_classification_outcome,
    build_classification_service,
    build_web_test_app,
    event_loop_turn,
)


def _results(first: str = "Notebook computers") -> list[dict[str, Any]]:
    names = (first, "Desktop computers", "Tablet computers")
    return [
        {
            "score": 0.9 - i * 0.1,
            "payload": {"original_id": f"4321150{i}", "class_name": n, "definition": n},
        }
        for i, n in enumerate(names)
    ]


def _outcome(
    query: str,
    first: str = "Notebook computers",
    *,
    results: list[dict[str, Any]] | None = None,
    rerank_degraded: bool = False,
) -> dict[str, Any]:
    return {
        "results": _results(first) if results is None else results,
        "version_config": {"base_url": "https://codes.test/", "tooltip": ""},
        "version_name": "v1",
        "collection_name": "test_collection",
        "query": query,
        "rerank_degraded": rerank_degraded,
    }


async def _get(app: FastAPI, path: str) -> httpx.Response:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        return await client.get(path)


class BaseExampleCacheTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.addCleanup(patch.stopall)
        self.now = 100.0
        self.cache = BaseExampleCache(ttl_seconds=60.0, clock=lambda: self.now)
        self.app = build_web_test_app(base_example_cache=self.cache)
        self.crawler_check = patch(
            "app.web.is_verified_google_search_crawler_request",
            new=AsyncMock(return_value=False),
        ).start()
        self.rate_limited = patch(
            "app.classifier_page_delivery.lookup_rate_limit_exceeded",
            new=AsyncMock(return_value=False),
        ).start()
        self.classify = patch(
            "app.classification_service.perform_classification",
            side_effect=lambda **kw: _outcome(kw["query"]),
        ).start()

    async def test_canonical_base_page_caches_unlocked_past_rate_limit(self) -> None:
        first = await _get(self.app, "/UNSPSC/")
        self.assertEqual(first.status_code, 200)
        self.assertIn("Finished in", first.text)
        self.assertEqual(self.classify.call_count, 1)

        patch("app.classifier_page_delivery.RESULT_LOCK_ENABLED", True).start()
        patch("app.web.RESULT_LOCK_ENABLED", True).start()
        self.rate_limited.return_value = True
        self.rate_limited.reset_mock()

        res = await _get(self.app, "/UNSPSC/?utm_source=google")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(self.classify.call_count, 1)
        self.rate_limited.assert_not_awaited()
        self.assertIn("Desktop computers", res.text)
        self.assertNotIn("data-result-lock", res.text)
        self.assertNotIn("Finished in", res.text)

    async def test_hs_ebay_landing_page_example_caches_past_rate_limit(self) -> None:
        first = await _get(self.app, "/hs-tariff-code-ebay/")
        self.assertEqual(first.status_code, 200)
        self.assertIn("Finished in", first.text)
        self.assertIn('data-share-url="/HS/', first.text)
        self.assertEqual(self.classify.call_count, 1)

        patch("app.classifier_page_delivery.RESULT_LOCK_ENABLED", True).start()
        patch("app.web.RESULT_LOCK_ENABLED", True).start()
        self.rate_limited.return_value = True
        self.rate_limited.reset_mock()

        res = await _get(self.app, "/hs-tariff-code-ebay/?utm_source=google")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(self.classify.call_count, 1)
        self.rate_limited.assert_not_awaited()
        self.assertIn("Desktop computers", res.text)
        self.assertIn('data-share-url="/HS/', res.text)
        self.assertNotIn("data-result-lock", res.text)
        self.assertNotIn("Finished in", res.text)

    async def test_non_canonical_and_matching_query_ssr_bypass_cache(self) -> None:
        config = CLASSIFIER_CONFIG["UNSPSC"]
        ver = next(iter(config["versions"]))
        example = normalize_product_description(config["example"])
        top_k = get_default_top_k("UNSPSC")
        key = canonical_base_example_key("UNSPSC", ver, top_k, example)
        self.assertEqual(key, "UNSPSC")
        assert key is not None

        isic_v2 = list(CLASSIFIER_CONFIG["ISIC"]["versions"])[1].replace(" ", "%20")
        await _get(self.app, "/UNSPSC/?top_k=7")
        await _get(self.app, f"/ISIC/?version={isic_v2}")
        self.assertEqual(self.classify.call_count, 2)
        self.assertIsNone(self.cache.get(key))

        req = Request(
            {"type": "http", "app": self.app, "method": "GET", "path": "/UNSPSC/"}
        )

        async def seed() -> tuple[dict[str, object], bool, bool, str]:
            return await maybe_seed_classifier_page_results(
                req,
                "UNSPSC",
                example,
                config["example"],
                ver,
                top_k,
                allow_query_ssr=True,
            )

        _, is_default, _, state = await seed()
        self.assertFalse(is_default)
        self.assertEqual(state, "success")
        self.assertIsNone(self.cache.get(key))

        cached = build_classification_outcome(results=_results("Cached"), query=example)
        self.cache.set(key, cached)
        self.classify.side_effect = lambda **kw: _outcome(kw["query"], "Fresh SSR")
        seeded, _, _, _ = await seed()
        results = seeded["results_for_query"]
        assert isinstance(results, list)
        self.assertEqual(self.classify.call_count, 4)
        self.assertEqual(results[0]["payload"]["class_name"], "Fresh SSR")
        self.assertIs(self.cache.get(key), cached)

    async def test_ttl_expiry_reclassifies_and_refreshes_entry(self) -> None:
        self.classify.side_effect = [
            _outcome("q", "Initial"),
            _outcome("q", "Refreshed"),
        ]
        self.assertIn("Initial", (await _get(self.app, "/UNSPSC/")).text)
        self.now += 59.0
        self.assertIn("Initial", (await _get(self.app, "/UNSPSC/")).text)
        self.assertEqual(self.classify.call_count, 1)

        self.now += 1.0
        self.assertIn("Refreshed", (await _get(self.app, "/UNSPSC/")).text)
        self.assertIn("Refreshed", (await _get(self.app, "/UNSPSC/")).text)
        self.assertEqual(self.classify.call_count, 2)

    async def test_failures_empty_and_degraded_outcomes_are_not_cached(self) -> None:
        self.classify.side_effect = [
            RuntimeError("upstream timeout"),
            ClassificationQueueFull(),
            _outcome("q", results=[]),
            _outcome("q", "Degraded", rerank_degraded=True),
            _outcome("q", "Healthy", rerank_degraded=False),
        ]
        for expected in (1, 2, 3, 4):
            self.assertEqual((await _get(self.app, "/UNSPSC/")).status_code, 200)
            self.assertEqual(self.classify.call_count, expected)

        self.assertIn("Healthy", (await _get(self.app, "/UNSPSC/")).text)
        self.assertIn("Healthy", (await _get(self.app, "/UNSPSC/")).text)
        self.assertEqual(self.classify.call_count, 5)

    async def test_concurrent_cold_misses_coalesce_to_single_classification(
        self,
    ) -> None:
        executor = ClassificationExecutor()
        self.addAsyncCleanup(executor.close)
        self.app.state.classification_service = build_classification_service(
            executor=executor
        )

        started = threading.Event()
        release = threading.Event()
        all_entered = asyncio.Event()
        entered = 0

        async def track_entry(_request: Request) -> bool:
            nonlocal entered
            entered += 1
            if entered == 3:
                all_entered.set()
            return False

        def slow_classify(**kw: Any) -> dict[str, Any]:
            started.set()
            if not release.wait(timeout=5.0):
                raise TimeoutError("timed out waiting to release classification")
            return _outcome(kw["query"], "Coalesced")

        self.crawler_check.side_effect = track_entry
        self.classify.side_effect = slow_classify

        tasks = [asyncio.create_task(_get(self.app, "/UNSPSC/")) for _ in range(3)]
        try:
            self.assertTrue(await asyncio.to_thread(started.wait, 5.0))
            await asyncio.wait_for(all_entered.wait(), timeout=5.0)
            await event_loop_turn()
        finally:
            release.set()

        responses = await asyncio.gather(*tasks)
        self.assertEqual(self.classify.call_count, 1)
        for res in responses:
            self.assertEqual(res.status_code, 200)
            self.assertIn("Coalesced", res.text)
        timed_responses = [res for res in responses if "Finished in" in res.text]
        self.assertEqual(len(timed_responses), 1)

    async def test_concurrent_waiter_succeeds_after_first_cold_miss_fails(
        self,
    ) -> None:
        executor = ClassificationExecutor()
        self.addAsyncCleanup(executor.close)
        self.app.state.classification_service = build_classification_service(
            executor=executor
        )

        first_started = threading.Event()
        release_first = threading.Event()
        both_entered = asyncio.Event()
        entered = 0
        calls = 0

        async def track_entry(_request: Request) -> bool:
            nonlocal entered
            entered += 1
            if entered == 2:
                both_entered.set()
            return False

        def flaky_classify(**kw: Any) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            if calls == 1:
                first_started.set()
                if not release_first.wait(timeout=5.0):
                    raise TimeoutError("timed out waiting to release failing call")
                raise RuntimeError("transient upstream failure")
            return _outcome(kw["query"], "Recovered")

        self.crawler_check.side_effect = track_entry
        self.classify.side_effect = flaky_classify

        tasks = [asyncio.create_task(_get(self.app, "/UNSPSC/")) for _ in range(2)]
        try:
            self.assertTrue(await asyncio.to_thread(first_started.wait, 5.0))
            await asyncio.wait_for(both_entered.wait(), timeout=5.0)
            await event_loop_turn()
        finally:
            release_first.set()

        responses = await asyncio.gather(*tasks)
        self.assertEqual(self.classify.call_count, 2)
        for res in responses:
            self.assertEqual(res.status_code, 200)
        succeeded = [res for res in responses if "Recovered" in res.text]
        self.assertEqual(len(succeeded), 1)
        self.assertIn("Finished in", succeeded[0].text)

        self.crawler_check.side_effect = None
        cached = await _get(self.app, "/UNSPSC/")
        self.assertEqual(self.classify.call_count, 2)
        self.assertIn("Recovered", cached.text)
        self.assertNotIn("Finished in", cached.text)


class RerankDegradedAndStartupTests(unittest.TestCase):
    def test_complete_classification_sets_rerank_degraded(self) -> None:
        config = CLASSIFIER_CONFIG["UNSPSC"]
        ver = next(iter(config["versions"]))
        embed = MagicMock(
            embed=MagicMock(return_value=[0.1] * (config.get("embed_dims") or 8))
        )
        point = SimpleNamespace(id=1, score=0.8, payload=_results()[0]["payload"])
        qdrant = MagicMock(
            scroll=MagicMock(return_value=([], None)),
            query_points=MagicMock(return_value=SimpleNamespace(points=[point])),
        )
        prepared = prepare_classification(
            embed, qdrant, "portable laptop", "UNSPSC", ver
        )

        failing = MagicMock(rerank=MagicMock(side_effect=RuntimeError("unavailable")))
        healthy = MagicMock(rerank=MagicMock(return_value=[0.91]))
        for reranker, expected in ((failing, True), (healthy, False), (None, False)):
            res = complete_classification(
                prepared, embed, qdrant, top_k=3, reranker=reranker
            )
            self.assertIs(res["rerank_degraded"], expected)

    def test_assign_startup_clients_attaches_base_example_cache(self) -> None:
        test_app = FastAPI()
        main.assign_startup_clients(test_app, main.StartupClients(), MagicMock())
        self.assertIsInstance(test_app.state.base_example_cache, BaseExampleCache)
