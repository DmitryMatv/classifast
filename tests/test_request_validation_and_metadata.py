import json
import re
import unittest
from html import escape
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.classifier_config import CLASSIFIER_CONFIG
from app.classifier_page_delivery import build_classifier_page_context
from app.dependencies import templates
from app.main import RequestPolicyMiddleware
from tests.helpers import build_web_test_app


def _build_middleware_test_app() -> FastAPI:
    app = FastAPI()
    app.add_middleware(RequestPolicyMiddleware)

    @app.get("/echo")
    async def echo(request: Request):
        return JSONResponse({"q": request.query_params.get("q", "")})

    return app


def _build_query_normalization_test_app() -> FastAPI:
    app = FastAPI()
    app.add_middleware(RequestPolicyMiddleware)

    @app.get("/echo")
    async def echo(request: Request):
        return JSONResponse({"q": request.query_params.get("q", "")})

    @app.get("/{classifier_type}/fragment")
    async def fragment_echo(request: Request, classifier_type: str):
        return JSONResponse(
            {
                "classifier_type": classifier_type,
                "query": request.url.query,
            }
        )

    return app


class RequestValidationTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = _build_middleware_test_app()

    async def test_long_benign_query_is_not_rejected_by_double_counted_length(self):
        transport = httpx.ASGITransport(app=self.app)
        long_query = ("industrial-pump-" * 240).rstrip("-")

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            response = await client.get("/echo", params={"q": long_query})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["q"], long_query)

    async def test_oversized_query_key_is_rejected(self):
        transport = httpx.ASGITransport(app=self.app)
        oversized_key = "k" * 5001

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            response = await client.get(f"/echo?{oversized_key}=1")

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"], "INVALID_ENCODING")

    async def test_suspicious_encoding_pattern_is_still_rejected(self):
        transport = httpx.ASGITransport(app=self.app)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            response = await client.get("/echo?q=%25%25%25")

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"], "INVALID_ENCODING")

    async def test_repeated_digit_block_is_rejected(self):
        transport = httpx.ASGITransport(app=self.app)
        # 32 and 48 digits stay under the separate 50-digit rule.
        repeated_blocks = ["12" * 16, "123" * 16]

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            for block in repeated_blocks:
                with self.subTest(block=block):
                    response = await client.get("/echo", params={"q": block})
                    self.assertEqual(response.status_code, 400)
                    self.assertEqual(response.json()["error"], "INVALID_ENCODING")

    async def test_html_injection_pattern_is_case_insensitive(self):
        transport = httpx.ASGITransport(app=self.app)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            for encoded in ("%3c%3c", "%3C%3C", "%3c%3C", "%3e%3e", "%3E%3E"):
                with self.subTest(encoded=encoded):
                    response = await client.get(f"/echo?q={encoded}")
                    self.assertEqual(response.status_code, 400)
                    self.assertEqual(response.json()["error"], "INVALID_ENCODING")

    async def test_query_values_are_not_glued_to_raw_query_in_pattern_check(self):
        transport = httpx.ASGITransport(app=self.app)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            # 30 digits (< 50) and 36 hex chars (< 64) would exceed the limits
            # if url.query and decoded values were concatenated without a space.
            for query in ("1234567890" * 3, "a1b2c3d4e5f6" * 3):
                with self.subTest(query=query):
                    response = await client.get("/echo", params={"q": query})
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.json()["q"], query)

    async def test_repeated_query_param_earlier_value_is_checked(self):
        transport = httpx.ASGITransport(app=self.app)
        encoded_fifty_ones = "%31" * 50

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            response = await client.get(f"/echo?q={encoded_fifty_ones}&q=safe")

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"], "INVALID_ENCODING")

    async def test_short_digit_sequences_are_not_rejected(self):
        transport = httpx.ASGITransport(app=self.app)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            for query in ["43211503", "2024-01-15", "1212121212"]:
                with self.subTest(query=query):
                    response = await client.get("/echo", params={"q": query})
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.json()["q"], query)

    async def test_cloudflare_bypass_spam_is_blocked(self):
        transport = httpx.ASGITransport(app=self.app)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            response = await client.get(
                "/echo?q=cfRLUnblockHandlers2920return20false253B20window.copyOriginalId28274321161927252C20this29"
            )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"], "INVALID_ENCODING")

    async def test_copyOriginalId_spam_is_blocked(self):
        transport = httpx.ASGITransport(app=self.app)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            response = await client.get(
                "/echo?q=copyOriginalId25282527114125272C2520this25292520return2520false3B2520window.copyOriginalId25282527114125272C2520this2529"
            )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"], "INVALID_ENCODING")


class QueryNormalizationMiddlewareTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = _build_query_normalization_test_app()
        cls.classifier_type = "NAICS"

    async def test_redirects_only_for_whitespace_normalization(self):
        transport = httpx.ASGITransport(app=self.app)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            response = await client.get("/echo?q=%20industrial%20%20pump%20")

        self.assertEqual(response.status_code, 308)
        self.assertEqual(
            response.headers["Location"],
            "http://testserver/echo?q=industrial%20pump",
        )

    async def test_fragment_keeps_existing_semantic_params_without_redirect(self):
        transport = httpx.ASGITransport(app=self.app)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            response = await client.get(
                f"/{self.classifier_type}/fragment",
                params={
                    "product_description": "pump",
                    "push_url": "false",
                    "top_k": "30",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["query"],
            "product_description=pump&push_url=false&top_k=30",
        )


class RequestPolicyStackTests(unittest.IsolatedAsyncioTestCase):
    async def _get(self, url: str) -> httpx.Response:
        from app.main import app

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            return await client.get(url)

    def assert_security_headers(self, response: httpx.Response) -> None:
        self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")
        self.assertEqual(response.headers["X-Frame-Options"], "DENY")
        self.assertIn(
            "frame-ancestors 'none'", response.headers["Content-Security-Policy"]
        )

    async def test_routed_responses_get_security_and_timing_headers(self):
        for url, status in (("/robots.txt", 200), ("/NOPE/", 404)):
            with self.subTest(url=url):
                response = await self._get(url)
                self.assertEqual(response.status_code, status)
                self.assert_security_headers(response)
                float(response.headers["X-Process-Time"])

    async def test_rejected_and_redirected_urls_get_security_headers_only(self):
        for url, status in (
            ("/robots.txt?q=%25%25%25", 400),
            ("/robots.txt?q=a%20%20b", 308),
        ):
            with self.subTest(url=url):
                response = await self._get(url)
                self.assertEqual(response.status_code, status)
                self.assert_security_headers(response)
                self.assertNotIn("X-Process-Time", response.headers)

    async def test_small_responses_keep_length_and_skip_gzip(self):
        response = await self._get("/NOPE/")

        self.assertEqual(response.status_code, 404)
        self.assertNotIn("Content-Encoding", response.headers)
        self.assertEqual(response.headers["Content-Length"], str(len(response.content)))

    async def test_whitespace_redirect_runs_before_url_screening(self):
        response = await self._get("/robots.txt?q=%20a%20%20%25%25%25")

        self.assertEqual(response.status_code, 308)


class ClassifierPageMetadataTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = build_web_test_app(redis_client=object())
        if "UNSPSC" in CLASSIFIER_CONFIG:
            cls.classifier_type = "UNSPSC"
            cls.config = CLASSIFIER_CONFIG["UNSPSC"]
        else:
            cls.classifier_type, cls.config = next(
                (
                    (name, cfg)
                    for name, cfg in CLASSIFIER_CONFIG.items()
                    if cfg.get("versions")
                )
            )

    async def test_search_page_renders_query_specific_metadata(self):
        transport = httpx.ASGITransport(app=self.app)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            response = await client.get(f"/{self.classifier_type}/industrial_pump/")

        self.assertEqual(response.status_code, 200)
        self.assertIn(
            f"Find {self.classifier_type} category codes for INDUSTRIAL PUMP.",
            response.text,
        )
        blocks = re.findall(
            r'<script type="application/ld\+json">(.*?)</script>',
            response.text,
            re.DOTALL,
        )
        self.assertGreaterEqual(len(blocks), 4)
        parsed = [json.loads(block) for block in blocks]
        breadcrumb = next(
            item for item in parsed if item.get("@type") == "BreadcrumbList"
        )
        self.assertEqual(
            breadcrumb["itemListElement"][1]["item"],
            f"https://classifast.com/{self.classifier_type}/industrial_pump/",
        )

    async def test_search_page_json_ld_escapes_special_characters(self):
        transport = httpx.ASGITransport(app=self.app)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            response = await client.get(f"/{self.classifier_type}/men's_pump/")

        self.assertEqual(response.status_code, 200)
        blocks = re.findall(
            r'<script type="application/ld\+json">(.*?)</script>',
            response.text,
            re.DOTALL,
        )
        self.assertGreaterEqual(len(blocks), 4)
        parsed = [json.loads(block) for block in blocks]
        breadcrumb = next(
            item for item in parsed if item.get("@type") == "BreadcrumbList"
        )
        self.assertEqual(
            breadcrumb["itemListElement"][1]["name"],
            self.config["title"],
        )

        # Defense-in-depth: template-level JSON-LD serialization handles
        # backslashes, quotes, and script-closing tags safely.
        tricky_query = 'pump\\10 "</script><script>alert(1)</script>'
        tricky_description = 'Desc with "quotes", \\slash, & </script>'
        tricky_title = 'Title "quoted" \\1 </script><script>alert(1)</script>'
        tricky_canonical = (
            f'https://classifast.com/{self.classifier_type}/pump/?a=1&b="</script>'
        )
        fallback_classifier = next(
            name
            for name in CLASSIFIER_CONFIG
            if name
            not in {
                "UNSPSC",
                "ETIM",
                "NAICS",
                "ISIC",
                "HS",
                "NIC",
                "UK-SIC",
                "HTS",
                "NSN",
            }
        )
        fallback_config = {
            **CLASSIFIER_CONFIG[fallback_classifier],
            "title": tricky_title,
            "description": tricky_description,
        }
        first_version = next(iter(fallback_config["versions"]))
        context = build_classifier_page_context(
            classifier_type=fallback_classifier,
            config=fallback_config,
            display_example="pump",
            decoded_query=tricky_query,
            validated_version=first_version,
            first_version=first_version,
            top_k=10,
            default_top_k=10,
            canonical_url=tricky_canonical,
            results_data={},
            default_example_prefill=False,
            trigger_search_on_load=False,
            results_loaded=False,
        )
        rendered = templates.env.get_template("classifier_page.html").render(
            request=SimpleNamespace(
                query_params={},
                url_for=lambda name, **kw: f"/{name}",
            ),
            **context,
        )
        rendered_blocks = re.findall(
            r'<script type="application/ld\+json">(.*?)</script>',
            rendered,
            re.DOTALL,
        )
        self.assertGreaterEqual(len(rendered_blocks), 4)
        rendered_parsed = [json.loads(block) for block in rendered_blocks]
        rendered_faq = next(
            item for item in rendered_parsed if item.get("@type") == "FAQPage"
        )
        rendered_breadcrumb = next(
            item for item in rendered_parsed if item.get("@type") == "BreadcrumbList"
        )
        self.assertEqual(
            rendered_faq["mainEntity"][0]["acceptedAnswer"]["text"],
            tricky_description,
        )
        self.assertEqual(
            rendered_breadcrumb["itemListElement"][1]["name"],
            tricky_title,
        )
        self.assertEqual(
            rendered_breadcrumb["itemListElement"][1]["item"],
            tricky_canonical,
        )
        for block in rendered_blocks:
            self.assertNotIn("<script>", block)
            self.assertNotIn("</script>", block)

    async def test_fallback_classifier_base_page_json_ld_is_valid_json(self):
        fallback_classifier = next(
            name
            for name in CLASSIFIER_CONFIG
            if name
            not in {
                "UNSPSC",
                "ETIM",
                "NAICS",
                "ISIC",
                "HS",
                "NIC",
                "UK-SIC",
                "HTS",
                "NSN",
            }
        )
        transport = httpx.ASGITransport(app=self.app)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            response = await client.get(f"/{fallback_classifier}/")

        self.assertEqual(response.status_code, 200)
        blocks = re.findall(
            r'<script type="application/ld\+json">(.*?)</script>',
            response.text,
            re.DOTALL,
        )
        self.assertGreaterEqual(len(blocks), 4)
        for block in blocks:
            json.loads(block)

    async def test_base_page_keeps_generic_metadata(self):
        transport = httpx.ASGITransport(app=self.app)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            response = await client.get(f"/{self.classifier_type}/")

        self.assertEqual(response.status_code, 200)
        self.assertIn(
            f'<title id="page-title">{self._expected_generic_title()}</title>',
            response.text,
        )
        self.assertNotIn("industrial pump", response.text)
        blocks = re.findall(
            r'<script type="application/ld\+json">(.*?)</script>',
            response.text,
            re.DOTALL,
        )
        self.assertGreaterEqual(len(blocks), 4)
        parsed = [json.loads(block) for block in blocks]
        breadcrumb = next(
            item for item in parsed if item.get("@type") == "BreadcrumbList"
        )
        self.assertEqual(
            breadcrumb["itemListElement"][1]["item"],
            f"https://classifast.com/{self.classifier_type}/",
        )

    async def test_homepage_renders_stable_desktop_auth_slot(self):
        transport = httpx.ASGITransport(app=self.app)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            response = await client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn('class="auth-slot"', response.text)
        self.assertIn('data-auth-slot="desktop"', response.text)
        self.assertIn('id="desktop-auth-container"', response.text)
        self.assertIn('data-auth-slot="mobile"', response.text)
        self.assertIn('id="mobile-auth-container"', response.text)

    async def test_classifier_page_renders_stable_desktop_auth_slot(self):
        transport = httpx.ASGITransport(app=self.app)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            response = await client.get(f"/{self.classifier_type}/")

        self.assertEqual(response.status_code, 200)
        self.assertIn('class="auth-slot"', response.text)
        self.assertIn('data-auth-slot="desktop"', response.text)
        self.assertIn('id="desktop-auth-container"', response.text)
        self.assertIn('data-auth-slot="mobile"', response.text)
        self.assertIn('id="mobile-auth-container"', response.text)
        self.assertIn('aria-describedby="description-help"', response.text)
        self.assertIn('id="description-help"', response.text)

    @patch("app.classifier_page_delivery.RESULT_LOCK_ENABLED", False)
    async def test_search_page_gates_initial_loader_on_auth_ready(self):
        transport = httpx.ASGITransport(app=self.app)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            response = await client.get(f"/{self.classifier_type}/industrial_pump/")

        self.assertEqual(response.status_code, 200)
        self.assertIn('data-autoload-enabled="true"', response.text)
        self.assertIn('data-initial-query-present="true"', response.text)
        self.assertNotIn("data-initial-track-usage", response.text)
        self.assertIn('hx-sync="this:replace"', response.text)
        self.assertNotIn('id="initial-results-loader"', response.text)
        self.assertIn('data-auth-gated="true"', response.text)

    async def test_search_page_normalizes_invalid_version_in_rendered_form(self):
        transport = httpx.ASGITransport(app=self.app)
        default_version = next(iter(self.config["versions"]))

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            response = await client.get(
                f"/{self.classifier_type}/industrial_pump/",
                params={"version": "missing-version"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn(
            f'<option value="{escape(default_version)}" selected>',
            response.text,
        )
        self.assertNotIn(
            '<option value="missing-version" selected>',
            response.text,
        )

    @patch("app.classifier_page_delivery.RESULT_LOCK_ENABLED", False)
    @patch(
        "app.classification_service.perform_classification",
        side_effect=RuntimeError("no backend"),
    )
    async def test_base_page_falls_back_to_initial_loader_when_ssr_cannot_run(
        self,
        perform_classification_mock,
    ):
        transport = httpx.ASGITransport(app=self.app)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            response = await client.get(f"/{self.classifier_type}/")

        self.assertEqual(response.status_code, 200)
        self.assertIn('data-autoload-enabled="true"', response.text)
        self.assertIn('data-default-example-prefill="true"', response.text)
        self.assertNotIn("data-initial-track-usage", response.text)
        self.assertIn('hx-sync="this:replace"', response.text)
        self.assertNotIn('id="initial-results-loader"', response.text)
        self.assertIn('data-auth-gated="true"', response.text)
        perform_classification_mock.assert_called_once()

    async def test_every_configured_classifier_page_renders_valid_metadata(self):
        transport = httpx.ASGITransport(app=self.app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            for classifier_type, config in CLASSIFIER_CONFIG.items():
                first_version = next(iter(config["versions"]))
                version_config = config["versions"][first_version]
                empty_result = {
                    "results": [],
                    "version_config": dict(version_config),
                    "version_name": first_version,
                    "collection_name": version_config["collection_name"],
                    "query": "test query",
                }
                with (
                    self.subTest(classifier_type=classifier_type),
                    patch(
                        "app.classification_service.perform_classification",
                        return_value=empty_result,
                    ),
                ):
                    response = await client.get(f"/{classifier_type}/")
                    self.assertEqual(response.status_code, 200)
                    self.assertRegex(
                        response.text, r'<title id="page-title">[^<]+</title>'
                    )
                    blocks = re.findall(
                        r'<script type="application/ld\+json">(.*?)</script>',
                        response.text,
                        re.DOTALL,
                    )
                    self.assertGreaterEqual(len(blocks), 1)
                    for block in blocks:
                        json.loads(block)

    def _expected_generic_title(self) -> str:
        if self.classifier_type == "UNSPSC":
            return "UNSPSC Code Lookup, Search, Classify, Map | Classifast"
        if self.classifier_type == "NIC":
            return "NIC Code Finder (India): NIC 2008 and NIC 2025 Code Search | Classifast"
        if self.classifier_type == "UK-SIC":
            return "UK SIC Code Finder: UK SIC 2007 and UK SIC 2026 Code Search | Classifast"
        if self.classifier_type == "HTS":
            return "HTS Code Lookup, Search, Classify, Map | Classifast"
        return (
            f"{self.classifier_type.replace('-', ' ')} Code Lookup, Search, Classify, "
            "Map | Classifast"
        )


if __name__ == "__main__":
    unittest.main()
