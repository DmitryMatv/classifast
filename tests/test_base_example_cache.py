import asyncio
import unittest
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from fastapi import FastAPI

from app import main
from app.classification_executor import ClassificationQueueFull
from app.classifier_config import CLASSIFIER_CONFIG
from app.classifier_page_delivery import (
    BaseExampleCache,
    canonical_base_example_key,
    get_default_top_k,
    normalize_product_description,
    warm_base_example_cache,
)
from tests.helpers import (
    build_classification_outcome,
    build_web_test_app,
    event_loop_turn,
)


def _classification_result(
    query: str,
    *,
    class_name: str = "Notebook computers",
    version_name: str = "UNv260801 (27 Sep 2026)",
) -> dict[str, Any]:
    return {
        "results": [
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
        ],
        "version_config": {"base_url": "https://codes.test/", "tooltip": ""},
        "version_name": version_name,
        "collection_name": "test_collection",
        "query": query,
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
            ("ISIC", first_version, default_top_k),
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
        isic_default_key = (
            "ISIC",
            isic_versions[0],
            get_default_top_k("ISIC"),
        )
        self.assertIsNone(self.cache.get(isic_default_key))
        self.assertIsNone(
            self.cache.get(("ISIC", non_default_version, get_default_top_k("ISIC")))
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


class WarmBaseExampleCacheTests(unittest.IsolatedAsyncioTestCase):
    async def test_warms_all_standards_and_is_idempotent(self) -> None:
        service = MagicMock()
        service.classify = AsyncMock(
            side_effect=lambda **kwargs: build_classification_outcome(
                query=kwargs["query"],
                version_name=kwargs["version"],
            )
        )
        cache = BaseExampleCache()

        await warm_base_example_cache(service, cache)

        self.assertEqual(len(CLASSIFIER_CONFIG), 14)
        self.assertEqual(service.classify.await_count, len(CLASSIFIER_CONFIG))
        for classifier_type, config in CLASSIFIER_CONFIG.items():
            first_version = next(iter(config["versions"]))
            key = (classifier_type, first_version, get_default_top_k(classifier_type))
            outcome = cache.get(key)
            self.assertIsNotNone(outcome)
            assert outcome is not None
            self.assertEqual(
                outcome.query, normalize_product_description(config["example"])
            )

        await warm_base_example_cache(service, cache)
        self.assertEqual(service.classify.await_count, len(CLASSIFIER_CONFIG))

    async def test_continues_past_single_standard_failure(self) -> None:
        failing_standard = next(iter(CLASSIFIER_CONFIG))

        async def fake_classify(**kwargs: Any):
            if kwargs["classifier_type"] == failing_standard:
                raise RuntimeError("embedder unavailable")
            return build_classification_outcome(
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
            key = (classifier_type, first_version, get_default_top_k(classifier_type))
            if classifier_type == failing_standard:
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


if __name__ == "__main__":
    unittest.main()
