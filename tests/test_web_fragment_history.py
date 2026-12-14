import re
import unittest
from unittest.mock import AsyncMock, Mock, patch

import httpx

from app.classification_service import ClassificationOutcome
from app.classifier_config import CLASSIFIER_CONFIG
from app.query_enhancer import EnhancementStatus
from app.usage_tracker import UsageStatus
from tests.helpers import build_web_test_app


class FragmentHistoryContractTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = build_web_test_app()
        classifier_type, config = next(
            (
                (name, cfg)
                for name, cfg in CLASSIFIER_CONFIG.items()
                if cfg.get("versions")
            )
        )
        cls.classifier_type = classifier_type
        cls.version = next(iter(config["versions"]))

    def _classification_result(self) -> dict:
        return {
            "results": [
                {
                    "score": 0.91,
                    "payload": {
                        "original_id": "12345678",
                        "class_name": "Trash removal services",
                        "definition": "Collection and disposal of waste.",
                    },
                }
            ],
            "version_config": {
                "base_url": "",
                "tooltip": "",
            },
            "version_name": self.version,
            "collection_name": "test_collection",
            "query": "trash removal",
        }

    async def _request_fragment(self, **extra_params):
        params = {
            "product_description": "trash removal",
            "version": self.version,
            "top_k": 10,
        }
        params.update(extra_params)
        transport = httpx.ASGITransport(app=self.app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            return await client.get(f"/{self.classifier_type}/fragment", params=params)

    async def test_query_page_switch_follows_explicit_share_flag(self) -> None:
        transport = httpx.ASGITransport(app=self.app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            enabled = await client.get(
                f"/{self.classifier_type}/trash_removal/?enhance_query=1"
            )
            disabled = await client.get(f"/{self.classifier_type}/trash_removal/")

        self.assertEqual(enabled.status_code, 200)
        self.assertIn(
            'id="enhance-query-switch" name="enhance_query" value="1"', enabled.text
        )
        self.assertIn('role="switch" checked', enabled.text)
        self.assertNotIn('role="switch" checked', disabled.text)

    async def test_classifier_form_renders_classifier_type_attribute(self) -> None:
        transport = httpx.ASGITransport(app=self.app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            response = await client.get(f"/{self.classifier_type}/trash_removal/")

        self.assertEqual(response.status_code, 200)
        match = re.search(r'<form\s+id="classifier-form"[^>]*>', response.text)
        self.assertIsNotNone(match)
        assert match is not None
        self.assertIn(f'data-classifier-type="{self.classifier_type}"', match.group(0))

    def _allowed_usage(self) -> UsageStatus:
        return UsageStatus(
            allowed=True,
            remaining=9,
            limit=10,
            is_authenticated=False,
            is_pro=False,
            tracking_id="track-123",
        )

    @patch("app.web.is_verified_google_search_crawler_request", new_callable=AsyncMock)
    @patch("app.web.reserve_usage", new_callable=AsyncMock)
    @patch("app.classification_service.perform_classification")
    async def test_push_url_true_returns_one_cacheable_metered_response(
        self,
        perform_classification_mock: Mock,
        reserve_usage_mock: AsyncMock,
        crawler_check_mock: AsyncMock,
    ) -> None:
        perform_classification_mock.return_value = self._classification_result()
        reserve_usage_mock.return_value = self._allowed_usage()
        crawler_check_mock.return_value = False

        response = await self._request_fragment(push_url="true")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.headers["Cache-Control"],
            "public, max-age=600, stale-while-revalidate=3600",
        )
        self.assertEqual(
            response.headers["Cloudflare-CDN-Cache-Control"],
            "public, max-age=604800, stale-while-revalidate=604800",
        )
        self.assertEqual(
            response.headers["HX-Push-Url"],
            f"/{self.classifier_type}/trash_removal/",
        )
        self.assertNotIn("X-RateLimit-Remaining", response.headers)
        self.assertNotIn("X-RateLimit-Limit", response.headers)
        reserve_usage_mock.assert_awaited_once()
        perform_classification_mock.assert_called_once()

    @patch("app.web.is_verified_google_search_crawler_request", new_callable=AsyncMock)
    @patch("app.web.reserve_usage", new_callable=AsyncMock)
    async def test_enhancement_flag_reaches_service_and_share_url(
        self,
        reserve_usage_mock: AsyncMock,
        crawler_check_mock: AsyncMock,
    ) -> None:
        reserve_usage_mock.return_value = self._allowed_usage()
        crawler_check_mock.return_value = False
        result = self._classification_result()
        outcome = ClassificationOutcome(
            results=result["results"],
            version_config=result["version_config"],
            version_name=result["version_name"],
            collection_name=result["collection_name"],
            query=result["query"],
            elapsed_seconds=0.0,
            enhancement_status=EnhancementStatus.APPLIED,
        )
        with patch.object(
            self.app.state.classification_service,
            "classify",
            new_callable=AsyncMock,
            return_value=outcome,
        ) as classify:
            response = await self._request_fragment(push_url="true", enhance_query="1")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(
                response.headers["HX-Push-Url"],
                f"/{self.classifier_type}/trash_removal/?enhance_query=1",
            )
            self.assertIn("trash removal", response.text)
            self.assertNotIn("Waste collection service", response.text)
            self.assertEqual(classify.call_args.kwargs["query"], "trash removal")
            self.assertTrue(classify.call_args.kwargs["enhancement_enabled"])
            restored_response = await self._request_fragment(
                push_url="false", enhance_query="1"
            )
            self.assertEqual(restored_response.status_code, 200)
            self.assertNotIn("HX-Push-Url", restored_response.headers)
            self.assertTrue(classify.call_args.kwargs["enhancement_enabled"])
            await self._request_fragment(push_url="true")
            self.assertFalse(classify.call_args.kwargs["enhancement_enabled"])

    @patch("app.web.is_verified_google_search_crawler_request", new_callable=AsyncMock)
    @patch("app.web.reserve_usage", new_callable=AsyncMock)
    async def test_provider_failure_fragment_is_not_cached(
        self, reserve_usage_mock: AsyncMock, crawler_check_mock: AsyncMock
    ) -> None:
        reserve_usage_mock.return_value = self._allowed_usage()
        crawler_check_mock.return_value = False
        result = self._classification_result()
        outcome = ClassificationOutcome(
            results=result["results"],
            version_config=result["version_config"],
            version_name=result["version_name"],
            collection_name=result["collection_name"],
            query=result["query"],
            elapsed_seconds=0.0,
            enhancement_status=EnhancementStatus.FAILED,
        )
        with patch.object(
            self.app.state.classification_service,
            "classify",
            new_callable=AsyncMock,
            return_value=outcome,
        ):
            response = await self._request_fragment(enhance_query="1")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["Cache-Control"], "no-store, max-age=0")
        self.assertEqual(response.headers["Cloudflare-CDN-Cache-Control"], "no-store")

    @patch("app.web.is_verified_google_search_crawler_request", new_callable=AsyncMock)
    @patch("app.web.reserve_usage", new_callable=AsyncMock)
    @patch("app.classification_service.perform_classification")
    async def test_denied_usage_does_not_call_enhancer(
        self,
        perform_classification_mock: Mock,
        reserve_usage_mock: AsyncMock,
        crawler_check_mock: AsyncMock,
    ) -> None:
        reserve_usage_mock.return_value = UsageStatus(
            allowed=False,
            remaining=0,
            limit=10,
            is_authenticated=False,
            is_pro=False,
            tracking_id="track-123",
        )
        crawler_check_mock.return_value = False
        enhancer = Mock(enhance=AsyncMock())
        with (
            patch.object(self.app.state.classification_service, "_enhancer", enhancer),
            patch("app.classification_service.prepare_classification") as prepare,
        ):
            response = await self._request_fragment(enhance_query="1")
            self.assertIn("Sign in to continue", response.text)
            enhancer.enhance.assert_not_awaited()
            prepare.assert_not_called()
            perform_classification_mock.assert_not_called()

    @patch("app.web.is_verified_google_search_crawler_request", new_callable=AsyncMock)
    @patch("app.web.reserve_usage", new_callable=AsyncMock)
    @patch("app.classification_service.perform_classification")
    async def test_push_url_false_suppresses_history_but_still_tracks(
        self,
        perform_classification_mock: Mock,
        reserve_usage_mock: AsyncMock,
        crawler_check_mock: AsyncMock,
    ) -> None:
        perform_classification_mock.return_value = self._classification_result()
        reserve_usage_mock.return_value = self._allowed_usage()
        crawler_check_mock.return_value = False

        response = await self._request_fragment(push_url="false")

        self.assertEqual(response.status_code, 200)
        self.assertNotIn("HX-Push-Url", response.headers)
        reserve_usage_mock.assert_awaited_once()
        perform_classification_mock.assert_called_once()

    @patch("app.web.is_verified_google_search_crawler_request", new_callable=AsyncMock)
    @patch("app.web.reserve_usage", new_callable=AsyncMock)
    @patch("app.classification_service.perform_classification")
    async def test_legacy_track_usage_false_no_longer_bypasses_quota(
        self,
        perform_classification_mock: Mock,
        reserve_usage_mock: AsyncMock,
        crawler_check_mock: AsyncMock,
    ) -> None:
        perform_classification_mock.return_value = self._classification_result()
        reserve_usage_mock.return_value = self._allowed_usage()
        crawler_check_mock.return_value = False

        response = await self._request_fragment(push_url="false", track_usage="false")

        self.assertEqual(response.status_code, 200)
        reserve_usage_mock.assert_awaited_once()
        perform_classification_mock.assert_called_once()

    @patch("app.web.is_verified_google_search_crawler_request", new_callable=AsyncMock)
    @patch("app.web.reserve_usage", new_callable=AsyncMock)
    @patch("app.classification_service.perform_classification")
    async def test_legacy_url_change_false_only_suppresses_history(
        self,
        perform_classification_mock: Mock,
        reserve_usage_mock: AsyncMock,
        crawler_check_mock: AsyncMock,
    ) -> None:
        perform_classification_mock.return_value = self._classification_result()
        reserve_usage_mock.return_value = self._allowed_usage()
        crawler_check_mock.return_value = False

        response = await self._request_fragment(url_change="false")

        self.assertEqual(response.status_code, 200)
        self.assertNotIn("HX-Push-Url", response.headers)
        reserve_usage_mock.assert_awaited_once()
        perform_classification_mock.assert_called_once()

    @patch("app.web.is_verified_google_search_crawler_request", new_callable=AsyncMock)
    @patch("app.web.reserve_usage", new_callable=AsyncMock)
    @patch("app.classification_service.perform_classification")
    async def test_explicit_push_url_wins_over_legacy_url_change(
        self,
        perform_classification_mock: Mock,
        reserve_usage_mock: AsyncMock,
        crawler_check_mock: AsyncMock,
    ) -> None:
        perform_classification_mock.return_value = self._classification_result()
        reserve_usage_mock.return_value = self._allowed_usage()
        crawler_check_mock.return_value = False

        response = await self._request_fragment(
            push_url="true",
            url_change="false",
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn("HX-Push-Url", response.headers)
        reserve_usage_mock.assert_awaited_once()
        perform_classification_mock.assert_called_once()

    @patch("app.web.lookup_rate_limit_exceeded", new_callable=AsyncMock)
    @patch("app.web.is_verified_google_search_crawler_request", new_callable=AsyncMock)
    @patch("app.web.check_usage", new_callable=AsyncMock)
    @patch("app.web.reserve_usage", new_callable=AsyncMock)
    @patch("app.classification_service.perform_classification")
    async def test_public_example_fragment_skips_quota_and_stays_cacheable(
        self,
        perform_classification_mock: Mock,
        reserve_usage_mock: AsyncMock,
        check_usage_mock: AsyncMock,
        crawler_check_mock: AsyncMock,
        rate_limit_mock: AsyncMock,
    ) -> None:
        classifier_type, config = next(
            (name, cfg)
            for name, cfg in CLASSIFIER_CONFIG.items()
            if len(cfg.get("versions", {})) > 1 and cfg.get("example", "").strip()
        )
        non_default_version = list(config["versions"].keys())[1]
        example_query = config["example"].strip()
        result = self._classification_result()
        result["version_name"] = non_default_version
        result["query"] = example_query
        perform_classification_mock.return_value = result
        crawler_check_mock.return_value = False
        rate_limit_mock.return_value = False

        transport = httpx.ASGITransport(app=self.app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            response = await client.get(
                f"/{classifier_type}/fragment",
                params={
                    "product_description": f"  {example_query}  ",
                    "version": non_default_version,
                    "top_k": 10,
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn("public", response.headers["Cloudflare-CDN-Cache-Control"])
        check_usage_mock.assert_not_awaited()
        reserve_usage_mock.assert_not_awaited()
        rate_limit_mock.assert_awaited_once()
        perform_classification_mock.assert_called_once()

    @patch("app.web.lookup_rate_limit_exceeded", new_callable=AsyncMock)
    @patch("app.web.is_verified_google_search_crawler_request", new_callable=AsyncMock)
    @patch("app.classification_service.perform_classification")
    async def test_public_example_fragment_enforces_lookup_rate_limit(
        self,
        perform_classification_mock: Mock,
        crawler_check_mock: AsyncMock,
        rate_limit_mock: AsyncMock,
    ) -> None:
        example_query = CLASSIFIER_CONFIG[self.classifier_type]["example"].strip()
        crawler_check_mock.return_value = False
        rate_limit_mock.return_value = True

        response = await self._request_fragment(product_description=example_query)

        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.headers["Cache-Control"], "no-store, max-age=0")
        perform_classification_mock.assert_not_called()

    @patch("app.web.is_verified_google_search_crawler_request", new_callable=AsyncMock)
    @patch("app.web.reserve_usage", new_callable=AsyncMock)
    @patch("app.classification_service.prepare_classification")
    @patch("app.classification_service.perform_classification")
    async def test_example_fragment_still_charges_quota_for_enhance_unlock_top_k_or_invalid_version(
        self,
        perform_classification_mock: Mock,
        prepare_classification_mock: Mock,
        reserve_usage_mock: AsyncMock,
        crawler_check_mock: AsyncMock,
    ) -> None:
        example_query = CLASSIFIER_CONFIG[self.classifier_type]["example"].strip()
        result = self._classification_result()
        perform_classification_mock.return_value = result
        prepare_classification_mock.return_value = Mock(
            exact_outcome=Mock(return_value=result)
        )
        reserve_usage_mock.return_value = self._allowed_usage()
        crawler_check_mock.return_value = False

        enhanced = await self._request_fragment(
            product_description=example_query,
            enhance_query="1",
        )
        unlocked = await self._request_fragment(
            product_description=example_query,
            unlock="1",
        )
        non_default_top_k = await self._request_fragment(
            product_description=example_query,
            top_k=30,
        )
        invalid_version = await self._request_fragment(
            product_description=example_query,
            version="nonexistent-version",
        )

        self.assertEqual(enhanced.status_code, 200)
        self.assertEqual(unlocked.status_code, 200)
        self.assertEqual(non_default_top_k.status_code, 200)
        self.assertEqual(invalid_version.status_code, 200)
        self.assertEqual(reserve_usage_mock.await_count, 4)

    @patch("app.web.RESULT_LOCK_ENABLED", True)
    @patch("app.web.lookup_rate_limit_exceeded", new_callable=AsyncMock)
    @patch("app.web.is_verified_google_search_crawler_request", new_callable=AsyncMock)
    @patch("app.classification_service.perform_classification")
    async def test_example_fragment_with_result_lock_enabled_enforces_rate_limit(
        self,
        perform_classification_mock: Mock,
        crawler_check_mock: AsyncMock,
        rate_limit_mock: AsyncMock,
    ) -> None:
        example_query = CLASSIFIER_CONFIG[self.classifier_type]["example"].strip()
        crawler_check_mock.return_value = False
        rate_limit_mock.return_value = True

        response = await self._request_fragment(product_description=example_query)

        self.assertEqual(response.status_code, 429)
        perform_classification_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
