import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import redis.asyncio as redis
from fastapi import FastAPI, HTTPException
from polar.v2026_10.webhooks import PolarWebhookVerificationError

from app import payments
from app.clerk_auth import ClerkAuthenticationError, ClerkInfrastructureError
from app.mapping_store import MAPPING_PRODUCTS
from app.usage_tracker import GRACE_PERIOD_TTL, TIER_CACHE_TTL


def _build_test_app() -> FastAPI:
    app = FastAPI()
    app.include_router(payments.router, prefix="/api")
    redis_client = AsyncMock()
    pipeline = MagicMock()
    pipeline.__aenter__.return_value = pipeline
    pipeline.execute = AsyncMock(return_value=[1, True])
    redis_client.pipeline = MagicMock(return_value=pipeline)
    app.state.redis_client = redis_client
    return app


class ProductIdNormalizationTests(unittest.TestCase):
    def test_normalize_candidate_ids_handles_nested_supported_shapes(self) -> None:
        product_object = SimpleNamespace(
            id="object-id",
            product_id=["object-product-id", {"polar_product_id": "nested-polar-id"}],
        )

        normalized = payments._normalize_candidate_ids(
            [
                "prod_a, prod_b, ",
                {"id": "mapping-id", "product_id": ["mapping-product-id", ""]},
                product_object,
                None,
            ]
        )

        self.assertEqual(
            normalized,
            {
                "prod_a",
                "prod_b",
                "mapping-id",
                "mapping-product-id",
                "object-id",
                "object-product-id",
                "nested-polar-id",
            },
        )


class CheckoutRouteTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = _build_test_app()

    async def asyncSetUp(self) -> None:
        self.app.dependency_overrides.clear()

    async def asyncTearDown(self) -> None:
        self.app.dependency_overrides.clear()

    async def _post_json(self, path: str, payload: dict, headers: dict | None = None):
        transport = httpx.ASGITransport(app=self.app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            return await client.post(path, json=payload, headers=headers)

    async def test_create_checkout_requires_auth_header(self) -> None:
        response = await self._post_json(
            "/api/create-checkout",
            {"product_id": "prod_123"},
        )

        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.json()["detail"], "Missing Authorization header")

    async def test_create_checkout_uses_strict_session_auth_helper(self) -> None:
        self.app.dependency_overrides[payments.get_current_user_id] = lambda: "user_123"
        request = AsyncMock()
        request.json.return_value = {"return_url": "http://testserver/NAICS/"}
        request.base_url = "http://testserver/"
        request.app.state.redis_client = AsyncMock()
        polar_instance = MagicMock()
        polar_instance.checkouts.create = AsyncMock()
        polar_instance.checkouts.create.return_value = SimpleNamespace(
            url="https://polar.example/checkout"
        )
        polar_context = MagicMock()
        polar_context.__aenter__.return_value = polar_instance
        polar_context.__aexit__.return_value = None

        with (
            patch("app.clerk_auth.CLERK_PERMITTED_ORIGINS", "https://classifast.com"),
            patch.dict(
                os.environ,
                {"POLAR_PRO_PRODUCT_ID": "configured-pro-product"},
                clear=False,
            ),
            patch("app.payments.POLAR_ACCESS_TOKEN", "polar-token"),
            patch("app.payments.PolarAsync", return_value=polar_context),
            patch(
                "app.payments.get_clerk_user_details",
                new=AsyncMock(return_value={"email": None, "name": None}),
            ),
            patch(
                "app.payments.authenticate_clerk_token_with_session",
                new=AsyncMock(return_value=("user_123", "free")),
            ) as auth_mock,
        ):
            user_id = await payments.get_current_user_id("Bearer token")
            response = await payments.create_checkout(request, user_id=user_id)

        self.assertEqual(user_id, "user_123")
        self.assertEqual(response["url"], "https://polar.example/checkout")
        self.assertEqual(
            polar_instance.checkouts.create.call_args.kwargs["success_url"],
            "http://testserver/NAICS/?checkout=success",
        )
        request.app.state.redis_client.setex.assert_not_called()
        auth_mock.assert_awaited_once_with("token", validate_azp=True)

    async def test_create_checkout_rejects_existing_pro_subscriber(self) -> None:
        request = AsyncMock()
        request.json.return_value = {"return_url": "http://testserver/NAICS/"}
        request.base_url = "http://testserver/"
        polar_class = MagicMock()

        with (
            patch.dict(
                os.environ,
                {"POLAR_PRO_PRODUCT_ID": "configured-pro-product"},
                clear=False,
            ),
            patch("app.payments.POLAR_ACCESS_TOKEN", "polar-token"),
            patch("app.payments.PolarAsync", polar_class),
            patch(
                "app.payments.get_clerk_user_details",
                new=AsyncMock(
                    return_value={"email": None, "name": None, "tier": "pro"}
                ),
            ),
            self.assertRaises(HTTPException) as ctx,
        ):
            await payments.create_checkout(request, user_id="user_123")

        self.assertEqual(ctx.exception.status_code, 409)
        polar_class.assert_not_called()

    async def test_clerk_user_details_include_public_tier(self) -> None:
        captured_headers: dict[str, str] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured_headers.update(dict(request.headers))
            return httpx.Response(
                200,
                json={
                    "email_addresses": [{"id": "e1", "email_address": "a@b.c"}],
                    "primary_email_address_id": "e1",
                    "first_name": "Ada",
                    "public_metadata": {"tier": "pro"},
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with (
                patch("app.payments.CLERK_SECRET_KEY", "sk_test"),
                patch("app.payments.get_clerk_http_client", return_value=client),
            ):
                details = await payments.get_clerk_user_details("user_123")

        self.assertEqual(details, {"email": "a@b.c", "name": "Ada", "tier": "pro"})
        self.assertEqual(captured_headers["clerk-api-version"], "2026-08-20")

    async def test_update_clerk_user_metadata_uses_pooled_client_and_latest_api_version(
        self,
    ) -> None:
        captured: dict[str, object] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["method"] = request.method
            captured["url"] = str(request.url)
            captured["version"] = request.headers["clerk-api-version"]
            return httpx.Response(200, json={"id": "user_123"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with (
                patch("app.payments.CLERK_SECRET_KEY", "sk_test"),
                patch("app.payments.get_clerk_http_client", return_value=client),
            ):
                updated = await payments.update_clerk_user_metadata(
                    "user_123", {"tier": "pro"}
                )

        self.assertTrue(updated)
        self.assertEqual(captured["method"], "PATCH")
        self.assertEqual(
            captured["url"], "https://api.clerk.com/v1/users/user_123/metadata"
        )
        self.assertEqual(captured["version"], "2026-08-20")

    async def test_create_checkout_skips_azp_when_permitted_origins_not_configured(
        self,
    ) -> None:
        with (
            patch("app.clerk_auth.CLERK_PERMITTED_ORIGINS", ""),
            patch(
                "app.payments.authenticate_clerk_token_with_session",
                new=AsyncMock(return_value=("user_123", "free")),
            ) as auth_mock,
        ):
            user_id = await payments.get_current_user_id("Bearer token")

        self.assertEqual(user_id, "user_123")
        auth_mock.assert_awaited_once_with("token", validate_azp=False)

    async def test_create_checkout_rejects_invalid_session_from_strict_auth(
        self,
    ) -> None:
        with patch(
            "app.payments.authenticate_clerk_token_with_session",
            new=AsyncMock(side_effect=ClerkAuthenticationError("Invalid session")),
        ):
            with self.assertRaises(HTTPException) as ctx:
                await payments.get_current_user_id("Bearer token")

        self.assertEqual(ctx.exception.status_code, 401)
        self.assertEqual(ctx.exception.detail, "Invalid session")

    async def test_create_checkout_rejects_missing_azp_from_strict_auth(self) -> None:
        with patch(
            "app.payments.authenticate_clerk_token_with_session",
            new=AsyncMock(side_effect=ClerkAuthenticationError("Missing token origin")),
        ):
            with self.assertRaises(HTTPException) as ctx:
                await payments.get_current_user_id("Bearer token")

        self.assertEqual(ctx.exception.status_code, 401)
        self.assertEqual(ctx.exception.detail, "Missing token origin")

    async def test_create_checkout_maps_clerk_backend_failure_to_503(self) -> None:
        with patch(
            "app.payments.authenticate_clerk_token_with_session",
            new=AsyncMock(side_effect=ClerkInfrastructureError()),
        ):
            with self.assertRaises(HTTPException) as ctx:
                await payments.get_current_user_id("Bearer token")

        self.assertEqual(ctx.exception.status_code, 503)
        self.assertEqual(
            ctx.exception.detail,
            "Auth service unavailable now",
        )

    async def test_create_checkout_rejects_invalid_return_url(self) -> None:
        request = AsyncMock()
        request.json.return_value = {
            "return_url": "https://evil.example/checkout-complete",
        }
        request.base_url = "https://classifast.com/"

        with (
            patch("app.payments.POLAR_ACCESS_TOKEN", "polar-token"),
            self.assertRaises(HTTPException) as ctx,
        ):
            await payments.create_checkout(request, user_id="user_123")

        self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(ctx.exception.detail, "Invalid return_url")

    async def test_create_checkout_ignores_client_supplied_product_id(self) -> None:
        request = AsyncMock()
        request.json.return_value = {
            "product_id": "attacker-product",
            "return_url": "http://testserver/NAICS/",
        }
        request.base_url = "http://testserver/"
        request.app.state.redis_client = AsyncMock()
        polar_instance = MagicMock()
        polar_instance.checkouts.create = AsyncMock()
        polar_instance.checkouts.create.return_value = SimpleNamespace(
            url="https://polar.example/checkout"
        )
        polar_context = MagicMock()
        polar_context.__aenter__.return_value = polar_instance
        polar_context.__aexit__.return_value = None

        with (
            patch.dict(
                os.environ,
                {"POLAR_PRO_PRODUCT_ID": "configured-pro-product"},
                clear=False,
            ),
            patch("app.payments.POLAR_ACCESS_TOKEN", "polar-token"),
            patch("app.payments.PolarAsync", return_value=polar_context),
            patch(
                "app.payments.get_clerk_user_details",
                new=AsyncMock(return_value={"email": None, "name": None}),
            ),
        ):
            response = await payments.create_checkout(request, user_id="user_123")

        self.assertEqual(response["url"], "https://polar.example/checkout")
        request_payload = polar_instance.checkouts.create.call_args.kwargs
        self.assertEqual(request_payload["products"], ["configured-pro-product"])
        self.assertEqual(request_payload["metadata"]["user_id"], "user_123")

    async def test_create_checkout_requires_pro_product_configuration(self) -> None:
        request = AsyncMock()
        request.json.return_value = {"return_url": "http://testserver/NAICS/"}
        request.base_url = "http://testserver/"

        with (
            patch.dict(
                os.environ,
                {"POLAR_PRO_PRODUCT_ID": ""},
                clear=False,
            ),
            patch("app.payments.POLAR_ACCESS_TOKEN", "polar-token"),
            self.assertRaises(HTTPException) as ctx,
        ):
            await payments.create_checkout(request, user_id="user_123")

        self.assertEqual(ctx.exception.status_code, 500)
        self.assertEqual(ctx.exception.detail, "Polar Pro product not configured")

    async def test_create_mapping_checkout_rejects_unknown_slug(self) -> None:
        response = await self._post_json(
            "/api/create-mapping-checkout",
            {
                "slug": "missing-product",
                "return_url": "http://testserver/mapping/missing-product/",
            },
        )

        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["detail"], "Mapping product not found")

    async def test_create_mapping_checkout_rejects_invalid_return_url(self) -> None:
        response = await self._post_json(
            "/api/create-mapping-checkout",
            {
                "slug": next(iter(MAPPING_PRODUCTS)),
                "return_url": "https://evil.example/mapping/redirect/",
            },
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"], "Invalid return_url")

    async def test_create_mapping_checkout_uses_configured_polar_product_id(
        self,
    ) -> None:
        product = next(iter(MAPPING_PRODUCTS.values()))
        polar_instance = MagicMock()
        polar_instance.checkouts.create = AsyncMock()
        polar_instance.checkouts.create.return_value = SimpleNamespace(
            url="https://polar.example/checkout"
        )
        polar_context = MagicMock()
        polar_context.__aenter__.return_value = polar_instance
        polar_context.__aexit__.return_value = None

        with (
            patch("app.payments.POLAR_ACCESS_TOKEN", "polar-token"),
            patch("app.payments.PolarAsync", return_value=polar_context),
        ):
            response = await self._post_json(
                "/api/create-mapping-checkout",
                {
                    "slug": product.slug,
                    "return_url": f"http://testserver/mapping/{product.slug}/",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["url"], "https://polar.example/checkout")
        polar_instance.checkouts.create.assert_called_once()
        request_payload = polar_instance.checkouts.create.call_args.kwargs
        self.assertEqual(request_payload["products"], [product.polar_product_id])
        self.assertEqual(request_payload["metadata"]["mapping_slug"], product.slug)
        self.assertEqual(
            request_payload["success_url"],
            f"http://testserver/mapping/{product.slug}/?checkout=success",
        )

    async def test_create_mapping_checkout_preserves_original_exception(self) -> None:
        request = AsyncMock()
        product = next(iter(MAPPING_PRODUCTS.values()))
        request.json.return_value = {
            "slug": product.slug,
            "return_url": f"http://testserver/mapping/{product.slug}/",
        }
        request.base_url = "http://testserver/"
        original_error = RuntimeError("polar create failed")
        polar_instance = MagicMock()
        polar_instance.checkouts.create = AsyncMock()
        polar_instance.checkouts.create.side_effect = original_error
        polar_context = MagicMock()
        polar_context.__aenter__.return_value = polar_instance
        polar_context.__aexit__.return_value = None

        with (
            patch("app.payments.POLAR_ACCESS_TOKEN", "polar-token"),
            patch("app.payments.PolarAsync", return_value=polar_context),
            patch("app.payments.logger.error") as logger_error_mock,
            self.assertRaises(HTTPException) as ctx,
        ):
            await payments.create_mapping_checkout(request)

        self.assertEqual(ctx.exception.status_code, 500)
        self.assertEqual(ctx.exception.detail, "Failed to create mapping checkout")
        self.assertIs(ctx.exception.__cause__, original_error)
        logger_error_mock.assert_called_once_with(
            f"Error creating mapping checkout: {original_error}",
            exc_info=True,
        )


class CheckoutRateLimitTests(unittest.IsolatedAsyncioTestCase):
    async def _post_mapping_checkout(self, app: FastAPI, slug: str):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            return await client.post(
                "/api/create-mapping-checkout",
                json={
                    "slug": slug,
                    "return_url": f"http://testserver/mapping/{slug}/",
                },
            )

    async def test_mapping_checkout_is_rate_limited_per_ip(self) -> None:
        app = _build_test_app()
        pipeline = app.state.redis_client.pipeline.return_value
        pipeline.execute.side_effect = [[1, True], [2, False], [3, False]]
        product = next(iter(MAPPING_PRODUCTS.values()))
        polar_instance = MagicMock()
        polar_instance.checkouts.create = AsyncMock()
        polar_instance.checkouts.create.return_value = SimpleNamespace(
            url="https://polar.example/checkout"
        )
        polar_context = MagicMock()
        polar_context.__aenter__.return_value = polar_instance
        polar_context.__aexit__.return_value = None

        with (
            patch("app.payments.POLAR_ACCESS_TOKEN", "polar-token"),
            patch("app.payments.PolarAsync", return_value=polar_context),
            patch("app.rate_limit.CHECKOUT_RATE_LIMIT", 2),
        ):
            first = await self._post_mapping_checkout(app, product.slug)
            second = await self._post_mapping_checkout(app, product.slug)
            third = await self._post_mapping_checkout(app, product.slug)

        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        self.assertEqual(third.status_code, 429)
        self.assertEqual(polar_instance.checkouts.create.call_count, 2)

    async def test_checkout_rate_limit_fails_closed_without_redis(self) -> None:
        app = _build_test_app()
        app.state.redis_client = None

        response = await self._post_mapping_checkout(
            app, next(iter(MAPPING_PRODUCTS.values())).slug
        )

        self.assertEqual(response.status_code, 503)

    async def test_checkout_rate_limit_fails_closed_on_redis_error(self) -> None:
        app = _build_test_app()
        pipeline = app.state.redis_client.pipeline.return_value
        pipeline.execute.side_effect = redis.RedisError("down")

        response = await self._post_mapping_checkout(
            app, next(iter(MAPPING_PRODUCTS.values())).slug
        )

        self.assertEqual(response.status_code, 503)


class WebhookRouteTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = _build_test_app()

    async def _post_webhook(self, payload: bytes = b"{}") -> httpx.Response:
        transport = httpx.ASGITransport(app=self.app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            return await client.post(
                "/api/webhooks/polar",
                content=payload,
                headers={"content-type": "application/json"},
            )

    async def test_invalid_webhook_signature_is_rejected(self) -> None:
        with (
            patch("app.payments.POLAR_WEBHOOK_SECRET", "secret"),
            patch(
                "app.payments.validate_event",
                side_effect=PolarWebhookVerificationError("invalid signature"),
            ),
        ):
            response = await self._post_webhook()

        self.assertEqual(response.status_code, 403)
        self.assertEqual(response.json()["detail"], "Invalid webhook signature")

    async def test_trialing_subscription_update_routes_to_pro_tier_only_for_allowed_product(
        self,
    ) -> None:
        class DummyUpdatedPayload:
            type = "subscription.updated"

            def __init__(self, status: str, product_id: str | None) -> None:
                self.data = SimpleNamespace(
                    status=status,
                    product_id=product_id,
                    metadata={"user_id": "u1"},
                )

        with (
            patch.dict(
                os.environ,
                {"POLAR_PRO_PRODUCT_ID": "allowed-product"},
                clear=False,
            ),
            patch("app.payments.POLAR_WEBHOOK_SECRET", "secret"),
            patch(
                "app.payments.WebhookSubscriptionUpdatedPayload", DummyUpdatedPayload
            ),
            patch(
                "app.payments.validate_event",
                return_value=DummyUpdatedPayload("trialing", "allowed-product"),
            ),
            patch(
                "app.payments.handle_subscription_update",
                new_callable=AsyncMock,
            ) as handler_mock,
        ):
            response = await self._post_webhook()

        self.assertEqual(response.status_code, 200)
        handler_mock.assert_awaited_once()
        _, kwargs = handler_mock.await_args
        self.assertEqual(kwargs["tier"], "pro")
        self.assertIs(kwargs["redis_client"], self.app.state.redis_client)

    async def test_subscription_update_matches_configured_product_in_nested_items(
        self,
    ) -> None:
        class DummyUpdatedPayload:
            type = "subscription.updated"

            def __init__(self, status: str) -> None:
                self.data = SimpleNamespace(
                    status=status,
                    items=[{"product_id": "allowed-product"}],
                    metadata={"user_id": "u1"},
                )

        with (
            patch.dict(
                os.environ,
                {"POLAR_PRO_PRODUCT_ID": "allowed-product"},
                clear=False,
            ),
            patch("app.payments.POLAR_WEBHOOK_SECRET", "secret"),
            patch(
                "app.payments.WebhookSubscriptionUpdatedPayload", DummyUpdatedPayload
            ),
            patch(
                "app.payments.validate_event",
                return_value=DummyUpdatedPayload("trialing"),
            ),
            patch(
                "app.payments.handle_subscription_update",
                new_callable=AsyncMock,
            ) as handler_mock,
        ):
            response = await self._post_webhook()

        self.assertEqual(response.status_code, 200)
        handler_mock.assert_awaited_once()
        _, kwargs = handler_mock.await_args
        self.assertEqual(kwargs["tier"], "pro")

    async def test_subscription_update_matches_configured_product_in_prices(
        self,
    ) -> None:
        class DummyUpdatedPayload:
            type = "subscription.updated"

            def __init__(self, status: str) -> None:
                self.data = SimpleNamespace(
                    status=status,
                    prices=[{"product_id": "allowed-product"}],
                    metadata={"user_id": "u1"},
                )

        with (
            patch.dict(
                os.environ,
                {"POLAR_PRO_PRODUCT_ID": "allowed-product"},
                clear=False,
            ),
            patch("app.payments.POLAR_WEBHOOK_SECRET", "secret"),
            patch(
                "app.payments.WebhookSubscriptionUpdatedPayload", DummyUpdatedPayload
            ),
            patch(
                "app.payments.validate_event",
                return_value=DummyUpdatedPayload("trialing"),
            ),
            patch(
                "app.payments.handle_subscription_update",
                new_callable=AsyncMock,
            ) as handler_mock,
        ):
            response = await self._post_webhook()

        self.assertEqual(response.status_code, 200)
        handler_mock.assert_awaited_once()
        _, kwargs = handler_mock.await_args
        self.assertEqual(kwargs["tier"], "pro")

    async def test_non_allowlisted_subscription_update_is_ignored(self) -> None:
        class DummyUpdatedPayload:
            type = "subscription.updated"

            def __init__(self, status: str, product_id: str | None) -> None:
                self.data = SimpleNamespace(
                    status=status,
                    product_id=product_id,
                    metadata={"user_id": "u1"},
                )

        with (
            patch.dict(
                os.environ,
                {"POLAR_PRO_PRODUCT_ID": "allowed-product"},
                clear=False,
            ),
            patch("app.payments.POLAR_WEBHOOK_SECRET", "secret"),
            patch(
                "app.payments.WebhookSubscriptionUpdatedPayload", DummyUpdatedPayload
            ),
            patch(
                "app.payments.validate_event",
                return_value=DummyUpdatedPayload("trialing", "other-product"),
            ),
            patch(
                "app.payments.handle_subscription_update",
                new_callable=AsyncMock,
            ) as handler_mock,
        ):
            response = await self._post_webhook()

        self.assertEqual(response.status_code, 200)
        handler_mock.assert_not_awaited()

    async def test_missing_configured_product_id_returns_server_error(self) -> None:
        class DummyUpdatedPayload:
            type = "subscription.updated"

            def __init__(self, status: str, product_id: str | None) -> None:
                self.data = SimpleNamespace(
                    status=status,
                    product_id=product_id,
                    metadata={"user_id": "u1"},
                )

        with (
            patch.dict(
                os.environ,
                {"POLAR_PRO_PRODUCT_ID": ""},
                clear=False,
            ),
            patch("app.payments.POLAR_WEBHOOK_SECRET", "secret"),
            patch(
                "app.payments.WebhookSubscriptionUpdatedPayload", DummyUpdatedPayload
            ),
            patch(
                "app.payments.validate_event",
                return_value=DummyUpdatedPayload("trialing", "allowed-product"),
            ),
            patch(
                "app.payments.handle_subscription_update",
                new_callable=AsyncMock,
            ) as handler_mock,
        ):
            response = await self._post_webhook()

        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["detail"], "Polar Pro product not configured")
        handler_mock.assert_not_awaited()

    async def test_missing_configured_product_id_returns_server_error_without_product_identity(
        self,
    ) -> None:
        class DummyUpdatedPayload:
            type = "subscription.updated"

            def __init__(self, status: str) -> None:
                self.data = SimpleNamespace(status=status, metadata={"user_id": "u1"})

        with (
            patch.dict(
                os.environ,
                {"POLAR_PRO_PRODUCT_ID": ""},
                clear=False,
            ),
            patch("app.payments.POLAR_WEBHOOK_SECRET", "secret"),
            patch(
                "app.payments.WebhookSubscriptionUpdatedPayload", DummyUpdatedPayload
            ),
            patch(
                "app.payments.validate_event",
                return_value=DummyUpdatedPayload("trialing"),
            ),
            patch(
                "app.payments.handle_subscription_update",
                new_callable=AsyncMock,
            ) as handler_mock,
        ):
            response = await self._post_webhook()

        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["detail"], "Polar Pro product not configured")
        handler_mock.assert_not_awaited()

    async def test_allowlisted_subscription_canceled_event_skips_tier_update(
        self,
    ) -> None:
        class DummyCanceledPayload:
            type = "subscription.canceled"

            def __init__(self, product_id: str | None) -> None:
                self.data = SimpleNamespace(
                    product_id=product_id,
                    metadata={"user_id": "u1"},
                )

        with (
            patch.dict(
                os.environ,
                {"POLAR_PRO_PRODUCT_ID": "allowed-product"},
                clear=False,
            ),
            patch("app.payments.POLAR_WEBHOOK_SECRET", "secret"),
            patch(
                "app.payments.WebhookSubscriptionCanceledPayload",
                DummyCanceledPayload,
            ),
            patch(
                "app.payments.validate_event",
                return_value=DummyCanceledPayload("allowed-product"),
            ),
            patch(
                "app.payments.handle_subscription_update",
                new_callable=AsyncMock,
            ) as handler_mock,
        ):
            response = await self._post_webhook()

        self.assertEqual(response.status_code, 200)
        handler_mock.assert_not_awaited()

    async def test_allowlisted_subscription_revoked_event_skips_tier_update(
        self,
    ) -> None:
        class DummyRevokedPayload:
            type = "subscription.revoked"

            def __init__(self, product_id: str | None) -> None:
                self.data = SimpleNamespace(
                    product_id=product_id,
                    metadata={"user_id": "u1"},
                )

        with (
            patch.dict(
                os.environ,
                {"POLAR_PRO_PRODUCT_ID": "allowed-product"},
                clear=False,
            ),
            patch("app.payments.POLAR_WEBHOOK_SECRET", "secret"),
            patch(
                "app.payments.WebhookSubscriptionRevokedPayload",
                DummyRevokedPayload,
            ),
            patch(
                "app.payments.validate_event",
                return_value=DummyRevokedPayload("allowed-product"),
            ),
            patch(
                "app.payments.handle_subscription_update",
                new_callable=AsyncMock,
            ) as handler_mock,
        ):
            response = await self._post_webhook()

        self.assertEqual(response.status_code, 200)
        handler_mock.assert_not_awaited()

    async def test_subscription_update_without_product_identity_is_ignored(
        self,
    ) -> None:
        class DummyUpdatedPayload:
            type = "subscription.updated"

            def __init__(self, status: str) -> None:
                self.data = SimpleNamespace(status=status, metadata={"user_id": "u1"})

        with (
            patch.dict(
                os.environ,
                {"POLAR_PRO_PRODUCT_ID": "allowed-product"},
                clear=False,
            ),
            patch("app.payments.POLAR_WEBHOOK_SECRET", "secret"),
            patch(
                "app.payments.WebhookSubscriptionUpdatedPayload", DummyUpdatedPayload
            ),
            patch(
                "app.payments.validate_event",
                return_value=DummyUpdatedPayload("trialing"),
            ),
            patch(
                "app.payments.handle_subscription_update",
                new_callable=AsyncMock,
            ) as handler_mock,
        ):
            response = await self._post_webhook()

        self.assertEqual(response.status_code, 200)
        handler_mock.assert_not_awaited()

    async def test_allowlisted_canceled_subscription_update_routes_to_free_tier(
        self,
    ) -> None:
        class DummyUpdatedPayload:
            type = "subscription.updated"

            def __init__(self, status: str, product_id: str | None) -> None:
                self.data = SimpleNamespace(
                    status=status,
                    product_id=product_id,
                    metadata={"user_id": "u1"},
                )

        with (
            patch.dict(
                os.environ,
                {"POLAR_PRO_PRODUCT_ID": "allowed-product"},
                clear=False,
            ),
            patch("app.payments.POLAR_WEBHOOK_SECRET", "secret"),
            patch(
                "app.payments.WebhookSubscriptionUpdatedPayload", DummyUpdatedPayload
            ),
            patch(
                "app.payments.validate_event",
                return_value=DummyUpdatedPayload("canceled", "allowed-product"),
            ),
            patch(
                "app.payments.handle_subscription_update",
                new_callable=AsyncMock,
            ) as handler_mock,
        ):
            response = await self._post_webhook()

        self.assertEqual(response.status_code, 200)
        handler_mock.assert_awaited_once()
        _, kwargs = handler_mock.await_args
        self.assertEqual(kwargs["tier"], "free")
        self.assertIs(kwargs["redis_client"], self.app.state.redis_client)

    async def test_non_allowlisted_terminal_subscription_update_is_ignored(
        self,
    ) -> None:
        class DummyUpdatedPayload:
            type = "subscription.updated"

            def __init__(self, status: str, product_id: str | None) -> None:
                self.data = SimpleNamespace(
                    status=status,
                    product_id=product_id,
                    metadata={"user_id": "u1"},
                )

        with (
            patch.dict(
                os.environ,
                {"POLAR_PRO_PRODUCT_ID": "allowed-product"},
                clear=False,
            ),
            patch("app.payments.POLAR_WEBHOOK_SECRET", "secret"),
            patch(
                "app.payments.WebhookSubscriptionUpdatedPayload", DummyUpdatedPayload
            ),
            patch(
                "app.payments.validate_event",
                return_value=DummyUpdatedPayload("past_due", "other-product"),
            ),
            patch(
                "app.payments.handle_subscription_update",
                new_callable=AsyncMock,
            ) as handler_mock,
        ):
            response = await self._post_webhook()

        self.assertEqual(response.status_code, 200)
        handler_mock.assert_not_awaited()


class SubscriptionUpdateTierCacheTests(unittest.IsolatedAsyncioTestCase):
    async def test_handle_subscription_update_syncs_tier_cache_and_grace_after_clerk_success(
        self,
    ) -> None:
        redis_client = AsyncMock()
        subscription = SimpleNamespace(metadata={"user_id": "user_123"})

        with patch(
            "app.payments.update_clerk_user_metadata",
            new=AsyncMock(return_value=True),
        ) as clerk_mock:
            await payments.handle_subscription_update(
                subscription,
                tier="pro",
                redis_client=redis_client,
            )

        clerk_mock.assert_awaited_once_with("user_123", {"tier": "pro"})
        redis_client.setex.assert_any_await(
            "user_tier:user_123",
            TIER_CACHE_TTL,
            "pro",
        )
        redis_client.setex.assert_any_await(
            "checkout_grace:user_123",
            GRACE_PERIOD_TTL,
            "1",
        )
        self.assertEqual(redis_client.setex.await_count, 2)

    async def test_handle_subscription_update_does_not_set_grace_for_free_tier(
        self,
    ) -> None:
        redis_client = AsyncMock()
        subscription = SimpleNamespace(metadata={"user_id": "user_123"})

        with patch(
            "app.payments.update_clerk_user_metadata",
            new=AsyncMock(return_value=True),
        ):
            await payments.handle_subscription_update(
                subscription,
                tier="free",
                redis_client=redis_client,
            )

        redis_client.setex.assert_awaited_once_with(
            "user_tier:user_123",
            TIER_CACHE_TTL,
            "free",
        )

    async def test_handle_subscription_update_does_not_sync_redis_if_clerk_fails(
        self,
    ) -> None:
        redis_client = AsyncMock()
        subscription = SimpleNamespace(metadata={"user_id": "user_123"})

        with (
            patch(
                "app.payments.update_clerk_user_metadata",
                new=AsyncMock(return_value=False),
            ),
            self.assertRaises(HTTPException) as ctx,
        ):
            await payments.handle_subscription_update(
                subscription,
                tier="pro",
                redis_client=redis_client,
            )

        self.assertEqual(ctx.exception.status_code, 502)
        redis_client.setex.assert_not_awaited()

    async def test_handle_subscription_update_ignores_redis_sync_failure(
        self,
    ) -> None:
        redis_client = AsyncMock()
        redis_client.setex.side_effect = redis.RedisError("redis unavailable")
        subscription = SimpleNamespace(metadata={"user_id": "user_123"})

        with patch(
            "app.payments.update_clerk_user_metadata",
            new=AsyncMock(return_value=True),
        ):
            await payments.handle_subscription_update(
                subscription,
                tier="pro",
                redis_client=redis_client,
            )

        self.assertEqual(redis_client.setex.await_count, 2)


if __name__ == "__main__":
    unittest.main()
