import base64
import re
import unittest
from unittest.mock import AsyncMock, Mock, patch

import httpx
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from fastapi import FastAPI

from app import main
from app.cache_profiles import HTML_PAGE
from app.classifier_page_delivery import get_classifier_or_404
from app.usage_tracker import SignedInCaller
from tests.test_web_helpers import _build_test_app

RANKED_NAMES = ["Rank one pumps", "Rank two valves", "Rank three hoses", "Rank four"]
TEST_RESULT_KEY_SECRET = "test-result-key-secret-0123456789abcdef"


def _classification_result(scores=(0.9, 0.8, 0.7, 0.6)) -> dict:
    return {
        "results": [
            {
                "score": score,
                "payload": {
                    "original_id": f"10{rank}0",
                    "class_name": name,
                    "definition": f"{name} definition.",
                },
            }
            for rank, (name, score) in enumerate(zip(RANKED_NAMES, scores), start=1)
        ],
        "version_config": {"base_url": "https://codes.test/", "tooltip": ""},
        "version_name": "v1",
        "collection_name": "test_collection",
        "query": "industrial pump",
    }


def _enable_lock(enabled: bool) -> None:
    patch("app.web.RESULT_LOCK_ENABLED", enabled).start()
    patch("app.classifier_page_delivery.RESULT_LOCK_ENABLED", enabled).start()
    patch("app.result_seal.RESULT_KEY_SECRET", TEST_RESULT_KEY_SECRET).start()


def _sealed_cards(html: str) -> tuple[str, list[str]]:
    key_ids = re.findall(r'data-result-key-id="([^"]+)"', html)
    if len(key_ids) != 1:
        raise AssertionError(f"Expected one result key id, found {key_ids}")
    return key_ids[0], re.findall(r'data-sealed="([^"]+)"', html)


def _open_card(key: bytes, sealed: str) -> str:
    payload = base64.b64decode(sealed)
    return AESGCM(key).decrypt(payload[:12], payload[12:], None).decode()


async def _get(app: FastAPI, path: str, **params: str) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://testserver"
    ) as client:
        return await client.get(path, params=params)


class ResultLockFragmentTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = _build_test_app()

    def setUp(self) -> None:
        self.addCleanup(patch.stopall)
        _enable_lock(True)
        patch(
            "app.web.is_verified_google_search_crawler_request",
            new=AsyncMock(return_value=False),
        ).start()
        self.check_usage = patch("app.web.check_usage", new=AsyncMock()).start()
        self.reserve_usage = patch("app.web.reserve_usage", new=AsyncMock()).start()
        self.resolve_caller = patch(
            "app.web.resolve_signed_in_caller", new=AsyncMock(return_value=None)
        ).start()
        self.classify = patch(
            "app.classification_service.perform_classification"
        ).start()
        self.rate_limited = patch(
            "app.web.lookup_rate_limit_exceeded", new=AsyncMock(return_value=False)
        ).start()
        self.classify.return_value = _classification_result()

    async def _request_fragment(
        self, query: str = "industrial pump", **extra_params: str
    ) -> httpx.Response:
        transport = httpx.ASGITransport(app=self.app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            return await client.get(
                "/ISIC/fragment",
                params={"product_description": query, **extra_params},
            )

    def _assert_locked(self, html: str) -> None:
        self.assertIn(RANKED_NAMES[0], html)
        self.assertIn(RANKED_NAMES[3], html)
        for hidden in RANKED_NAMES[1:3]:
            self.assertNotIn(hidden, html)
        for hidden in ('"1020"', '"1030"', "codes.test/1020", "codes.test/1030"):
            self.assertNotIn(hidden, html)
        self.assertIn("codes.test/1010", html)
        self.assertEqual(html.count("data-result-lock"), 2)
        self.assertEqual(len(_sealed_cards(html)[1]), 2)
        self.assertIn("80.0%", html)
        self.assertIn("70.0%", html)

    async def test_anonymous_fragment_hides_ranks_two_and_three_without_quota(
        self,
    ) -> None:
        response = await self._request_fragment()

        self.assertEqual(response.status_code, 200)
        self._assert_locked(response.text)
        self.assertIn("public", response.headers["Cloudflare-CDN-Cache-Control"])
        self.check_usage.assert_not_awaited()
        self.reserve_usage.assert_not_awaited()

    async def test_pro_caller_opens_sealed_cards_with_the_render_key(self) -> None:
        fragment = await self._request_fragment()
        key_id, sealed = _sealed_cards(fragment.text)
        patch(
            "app.payments.resolve_signed_in_caller",
            new=AsyncMock(return_value=SignedInCaller(user_id="u1", is_pro=True)),
        ).start()

        key_response = await _get(main.app, "/api/result-key", id=key_id)

        self.assertEqual(key_response.status_code, 200)
        key = base64.b64decode(key_response.json()["key"])
        for sealed_card, rank in zip(sealed, (2, 3), strict=True):
            card = _open_card(key, sealed_card).strip()
            self.assertTrue(card.startswith("<li"))
            self.assertTrue(card.endswith("</li>"))
            self.assertIn("data-classification-result", card)
            self.assertIn(f'data-code="10{rank}0"', card)
            self.assertIn(f'data-url="https://codes.test/10{rank}0"', card)
            self.assertIn(RANKED_NAMES[rank - 1], card)

    async def test_each_render_gets_its_own_key(self) -> None:
        first = _sealed_cards((await self._request_fragment()).text)[0]
        second = _sealed_cards((await self._request_fragment()).text)[0]

        self.assertNotEqual(first, second)

    async def test_lock_cards_show_the_gap_to_the_top_match_when_it_is_close(
        self,
    ) -> None:
        self.classify.return_value = _classification_result((0.741, 0.676, 0.5, 0.4))

        response = await self._request_fragment()

        self.assertIn("Only 6.5% behind #1.", response.text)
        self.assertEqual(response.text.count("% behind"), 1)
        self.assertIn(
            "Check it with Pro before you rely on the top match.", response.text
        )
        self.assertIn('aria-label="Unlock result #2 with Pro"', response.text)
        self.assertIn('aria-label="Unlock result #3 with Pro"', response.text)

    async def test_pro_unlock_shows_every_rank_and_is_not_cached(self) -> None:
        self.resolve_caller.return_value = SignedInCaller(user_id="u1", is_pro=True)

        response = await self._request_fragment(unlock="1")

        self.assertEqual(response.status_code, 200)
        for name in RANKED_NAMES:
            self.assertIn(name, response.text)
        self.assertNotIn("data-result-lock", response.text)
        self.assertEqual(response.headers["Cloudflare-CDN-Cache-Control"], "no-store")
        self.assertIn("no-store", response.headers["Cache-Control"])
        self.check_usage.assert_not_awaited()

    async def test_non_pro_unlock_stays_locked_and_is_not_cached(self) -> None:
        self.resolve_caller.return_value = SignedInCaller(user_id="u1", is_pro=False)

        response = await self._request_fragment(unlock="1")

        self._assert_locked(response.text)
        self.assertEqual(response.headers["Cloudflare-CDN-Cache-Control"], "no-store")

    async def test_the_classifier_example_is_never_locked(self) -> None:
        example = get_classifier_or_404("ISIC")[1]["example"]

        response = await self._request_fragment(query=f"  {example} ")

        for name in RANKED_NAMES:
            self.assertIn(name, response.text)
        self.assertNotIn("data-result-lock", response.text)
        self.assertNotIn("data-sealed", response.text)
        self.assertIn("public", response.headers["Cloudflare-CDN-Cache-Control"])

    async def test_rate_limited_lookup_returns_429_without_classifying(self) -> None:
        self.rate_limited.return_value = True

        response = await self._request_fragment()

        self.assertEqual(response.status_code, 429)
        self.assertIn("Too many lookups", response.text)
        self.assertEqual(response.headers["Cloudflare-CDN-Cache-Control"], "no-store")
        self.classify.assert_not_called()

    async def test_pro_lookups_are_not_rate_limited(self) -> None:
        self.rate_limited.return_value = True
        self.resolve_caller.return_value = SignedInCaller(user_id="u1", is_pro=True)

        response = await self._request_fragment(unlock="1")

        self.assertEqual(response.status_code, 200)
        self.rate_limited.assert_not_awaited()

    async def test_ordinary_pro_lookups_skip_the_cap_and_stay_shared(self) -> None:
        self.rate_limited.return_value = True
        self.resolve_caller.return_value = SignedInCaller(user_id="u1", is_pro=True)

        response = await self._request_fragment()

        self.assertEqual(response.status_code, 200)
        self._assert_locked(response.text)
        self.assertIn("public", response.headers["Cloudflare-CDN-Cache-Control"])
        self.rate_limited.assert_not_awaited()

    async def test_free_signed_in_lookups_are_capped(self) -> None:
        self.rate_limited.return_value = True
        self.resolve_caller.return_value = SignedInCaller(user_id="u1", is_pro=False)

        response = await self._request_fragment()

        self.assertEqual(response.status_code, 429)
        self.classify.assert_not_called()

    async def test_verified_google_crawler_skips_the_cap(self) -> None:
        self.rate_limited.return_value = True
        patch(
            "app.web.is_verified_google_search_crawler_request",
            new=AsyncMock(return_value=True),
        ).start()

        response = await self._request_fragment()

        self.assertEqual(response.status_code, 200)
        self._assert_locked(response.text)
        self.assertIn("public", response.headers["Cloudflare-CDN-Cache-Control"])
        self.rate_limited.assert_not_awaited()

    async def test_unlock_request_is_not_cached_while_lock_is_disabled(self) -> None:
        _enable_lock(False)
        self.check_usage.return_value = Mock(allowed=True)
        self.reserve_usage.return_value = Mock(allowed=True)

        response = await self._request_fragment(unlock="1")

        for name in RANKED_NAMES:
            self.assertIn(name, response.text)
        self.assertEqual(response.headers["Cloudflare-CDN-Cache-Control"], "no-store")
        self.reserve_usage.assert_awaited_once()

    async def test_disabled_lock_keeps_metered_full_results(self) -> None:
        _enable_lock(False)
        self.check_usage.return_value = Mock(allowed=True)
        self.reserve_usage.return_value = Mock(allowed=True)

        response = await self._request_fragment()

        for name in RANKED_NAMES:
            self.assertIn(name, response.text)
        self.assertIn("public", response.headers["Cloudflare-CDN-Cache-Control"])
        self.check_usage.assert_awaited_once()
        self.rate_limited.assert_not_awaited()


class ResultLockSsrTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.addCleanup(patch.stopall)
        _enable_lock(True)
        self.is_crawler = patch(
            "app.web.is_verified_google_search_crawler_request",
            new=AsyncMock(return_value=True),
        ).start()
        self.classify = patch(
            "app.classification_service.perform_classification"
        ).start()
        self.classify.return_value = _classification_result()
        self.rate_limited = patch(
            "app.classifier_page_delivery.lookup_rate_limit_exceeded",
            new=AsyncMock(return_value=False),
        ).start()

    async def _get_page(self, path: str) -> httpx.Response:
        transport = httpx.ASGITransport(app=_build_test_app())
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            return await client.get(path)

    async def test_crawler_page_gets_the_same_locked_results(self) -> None:
        response = await self._get_page("/UNSPSC/laptop_computer/")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.text.count("data-result-lock>"), 2)
        self.assertEqual(len(_sealed_cards(response.text)[1]), 2)
        self.assertIn(RANKED_NAMES[0], response.text)
        for hidden in (RANKED_NAMES[1], RANKED_NAMES[2], '"1020"', '"1030"'):
            self.assertNotIn(hidden, response.text)
        self.assertEqual(
            response.headers["Cloudflare-CDN-Cache-Control"],
            HTML_PAGE.cloudflare_cache_control,
        )
        self.rate_limited.assert_not_awaited()

    async def test_example_results_on_the_base_page_stay_unlocked(self) -> None:
        response = await self._get_page("/UNSPSC/")

        self.assertEqual(response.status_code, 200)
        for name in RANKED_NAMES:
            self.assertIn(name, response.text)
        self.assertNotIn("data-result-lock>", response.text)
        self.assertNotIn("data-sealed", response.text)
        self.assertNotIn("data-result-key-id", response.text)

    async def test_rate_limited_base_page_loads_the_example_in_the_browser(
        self,
    ) -> None:
        self.is_crawler.return_value = False
        self.rate_limited.return_value = True

        response = await self._get_page("/UNSPSC/?top_k=7")

        self.assertEqual(response.status_code, 200)
        self.classify.assert_not_called()
        self.assertNotIn(RANKED_NAMES[0], response.text)
        self.assertIn('data-autoload-enabled="true"', response.text)
        self.assertEqual(response.headers["Cloudflare-CDN-Cache-Control"], "no-store")

    async def test_verified_crawler_base_page_skips_the_cap(self) -> None:
        self.rate_limited.return_value = True

        response = await self._get_page("/UNSPSC/?top_k=7")

        self.assertEqual(response.status_code, 200)
        for name in RANKED_NAMES:
            self.assertIn(name, response.text)
        self.assertEqual(
            response.headers["Cloudflare-CDN-Cache-Control"],
            HTML_PAGE.cloudflare_cache_control,
        )
        self.rate_limited.assert_not_awaited()

    async def test_classifier_page_disables_auth_gate_when_result_lock_is_enabled(
        self,
    ) -> None:
        response = await self._get_page("/UNSPSC/")

        self.assertEqual(response.status_code, 200)
        self.assertIn('data-auth-gated="false"', response.text)
        self.assertNotIn('data-auth-gated="true"', response.text)

    async def test_classifier_page_keeps_auth_gate_when_result_lock_is_disabled(
        self,
    ) -> None:
        _enable_lock(False)

        response = await self._get_page("/UNSPSC/")

        self.assertEqual(response.status_code, 200)
        self.assertIn('data-auth-gated="true"', response.text)
        self.assertNotIn('data-auth-gated="false"', response.text)


class ResultKeyEndpointTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.addCleanup(patch.stopall)
        _enable_lock(True)
        self.resolve_caller = patch(
            "app.payments.resolve_signed_in_caller",
            new=AsyncMock(return_value=None),
        ).start()
        self.key_id = base64.urlsafe_b64encode(bytes(range(16))).rstrip(b"=").decode()

    def _assert_not_stored(self, response: httpx.Response) -> None:
        self.assertEqual(response.headers["Cloudflare-CDN-Cache-Control"], "no-store")
        self.assertIn("no-store", response.headers["Cache-Control"])

    async def test_anonymous_caller_gets_401(self) -> None:
        response = await _get(main.app, "/api/result-key", id=self.key_id)

        self.assertEqual(response.status_code, 401)
        self.assertNotIn("key", response.json())
        self._assert_not_stored(response)

    async def test_signed_in_free_caller_gets_403(self) -> None:
        self.resolve_caller.return_value = SignedInCaller(user_id="u1", is_pro=False)

        response = await _get(main.app, "/api/result-key", id=self.key_id)

        self.assertEqual(response.status_code, 403)
        self.assertNotIn("key", response.json())
        self._assert_not_stored(response)

    async def test_pro_caller_gets_a_key_that_is_not_stored(self) -> None:
        self.resolve_caller.return_value = SignedInCaller(user_id="u1", is_pro=True)

        response = await _get(main.app, "/api/result-key", id=self.key_id)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(base64.b64decode(response.json()["key"])), 32)
        self._assert_not_stored(response)

    async def test_pro_caller_still_gets_a_key_when_redis_is_unavailable(
        self,
    ) -> None:
        from app.usage_tracker import TierResolution, resolve_signed_in_caller

        self.resolve_caller.side_effect = resolve_signed_in_caller
        previous_redis = getattr(main.app.state, "redis_client", None)
        main.app.state.redis_client = None
        try:
            with (
                patch(
                    "app.usage_tracker.extract_user_info_from_token",
                    new=AsyncMock(return_value=("u1", "pro")),
                ),
                patch(
                    "app.usage_tracker.fetch_clerk_user_tier",
                    new=AsyncMock(
                        return_value=TierResolution(status="confirmed_pro", tier="pro")
                    ),
                ) as clerk_mock,
            ):
                response = await _get(main.app, "/api/result-key", id=self.key_id)
        finally:
            main.app.state.redis_client = previous_redis

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(base64.b64decode(response.json()["key"])), 32)
        self._assert_not_stored(response)
        clerk_mock.assert_awaited_once_with("u1")

    async def test_malformed_key_ids_get_400_without_a_pro_check(self) -> None:
        self.resolve_caller.return_value = SignedInCaller(user_id="u1", is_pro=True)
        # The last character carries 2 bits, so another low nibble decodes to
        # the same bytes. Only the canonical spelling is accepted.
        non_canonical = self.key_id[:-1] + "x"
        malformed = (
            "",
            self.key_id + "==",
            self.key_id[:-1],
            self.key_id + "A",
            "+" + self.key_id[1:],
            non_canonical,
        )

        for key_id in malformed:
            with self.subTest(key_id=key_id):
                response = await _get(main.app, "/api/result-key", id=key_id)
                self.assertEqual(response.status_code, 400)
                self._assert_not_stored(response)
        missing = await _get(main.app, "/api/result-key")
        self.assertEqual(missing.status_code, 400)
        self._assert_not_stored(missing)
        self.resolve_caller.assert_not_awaited()

    async def test_failed_pro_check_gets_503_and_is_not_stored(self) -> None:
        self.resolve_caller.side_effect = ConnectionError("redis down")

        with self.assertLogs("app.payments", level="ERROR"):
            response = await _get(main.app, "/api/result-key", id=self.key_id)

        self.assertEqual(response.status_code, 503)
        self._assert_not_stored(response)


class ResultLockStartupTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.addCleanup(patch.stopall)
        patch.object(main, "RESULT_LOCK_ENABLED", True).start()
        self.start_clients = patch.object(
            main,
            "initialize_startup_clients",
            new=AsyncMock(side_effect=LookupError("clients started")),
        ).start()

    async def _start(self) -> None:
        async with main.lifespan(FastAPI()):
            pass

    async def test_startup_fails_without_a_long_enough_secret(self) -> None:
        for secret in ("", "x" * 31):
            with self.subTest(length=len(secret)):
                patch("app.result_seal.RESULT_KEY_SECRET", secret).start()
                with self.assertRaisesRegex(RuntimeError, "RESULT_KEY_SECRET"):
                    await self._start()
        self.start_clients.assert_not_awaited()

    async def test_startup_continues_with_a_32_character_secret(self) -> None:
        patch("app.result_seal.RESULT_KEY_SECRET", "x" * 32).start()

        with self.assertRaisesRegex(LookupError, "clients started"):
            await self._start()

    async def test_startup_needs_no_secret_while_the_lock_is_off(self) -> None:
        patch.object(main, "RESULT_LOCK_ENABLED", False).start()
        patch("app.result_seal.RESULT_KEY_SECRET", "").start()

        with self.assertRaisesRegex(LookupError, "clients started"):
            await self._start()


if __name__ == "__main__":
    unittest.main()
