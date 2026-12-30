import json
import re
import unittest
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from unittest.mock import AsyncMock, patch

import httpx

from app.hs_chapter_data import (
    build_hs_chapters_canonical_url,
    list_hs_chapter_codes,
)
from app.main import DYNAMIC_SITEMAP_URLS, build_sitemap_xml
from app.web import ETIM_WHOLESALE_DEFAULT_EXAMPLE, HS_EBAY_DEFAULT_EXAMPLE
from tests.helpers import build_web_test_app

STANDALONE_LANDING_PATHS = (
    "/hs-tariff-code-ebay/",
    "/etim-for-electrical-wholesale/",
    "/commodity-codes/",
    "/hs-code-checker/",
    "/hs-chapters/",
    "/naics-code-api/",
)

CLASSIFIER_LANDING_PATHS = (
    "/hs-tariff-code-ebay/",
    "/etim-for-electrical-wholesale/",
    "/commodity-codes/",
)


class _HeadAndTitleParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.in_head = False
        self.in_noscript = False
        self.in_title = False
        self.in_h1 = False
        self._buf: list[str] = []
        self.titles: list[str] = []
        self.h1s: list[str] = []
        self.canonicals: list[str] = []
        self.head_links: list[dict[str, str | None]] = []
        self.og_images: list[str] = []
        self.twitter_images: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if tag == "head":
            self.in_head = True
        elif tag == "noscript":
            self.in_noscript = True
        elif tag == "title":
            self.in_title = True
            self._buf = []
        elif tag == "h1":
            self.in_h1 = True
            self._buf = []
        elif tag == "link":
            if self.in_head and not self.in_noscript:
                self.head_links.append(attr_map)
            if attr_map.get("rel") == "canonical" and attr_map.get("href"):
                self.canonicals.append(attr_map["href"] or "")
        elif tag == "meta":
            content = attr_map.get("content") or ""
            if attr_map.get("property") == "og:image":
                self.og_images.append(content)
            elif attr_map.get("name") == "twitter:image":
                self.twitter_images.append(content)

    def handle_endtag(self, tag: str) -> None:
        if tag == "head":
            self.in_head = False
        elif tag == "noscript":
            self.in_noscript = False
        elif tag == "title" and self.in_title:
            self.in_title = False
            self.titles.append("".join(self._buf).strip())
        elif tag == "h1" and self.in_h1:
            self.in_h1 = False
            self.h1s.append("".join(self._buf).strip())

    def handle_data(self, data: str) -> None:
        if self.in_title or self.in_h1:
            self._buf.append(data)


class LandingPagesRegressionTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = build_web_test_app(redis_client=object())

    def _assert_valid_seo_page(self, path: str, html: str) -> None:
        parser = _HeadAndTitleParser()
        parser.feed(html)

        self.assertEqual(len(parser.titles), 1)
        self.assertTrue(parser.titles[0])
        self.assertEqual(len(parser.h1s), 1)
        self.assertTrue(parser.h1s[0])
        self.assertEqual(parser.canonicals, [f"https://classifast.com{path}"])

        self.assertEqual(len(parser.og_images), 1)
        self.assertTrue(
            parser.og_images[0].startswith("https://classifast.com/static/images/")
        )
        self.assertEqual(parser.twitter_images, parser.og_images)

        for link in parser.head_links:
            href = link.get("href") or ""
            if "fonts.googleapis.com" in href and link.get("rel") == "stylesheet":
                self.assertEqual(link.get("media"), "print")

        blocks = re.findall(
            r'<script type="application/ld\+json">(.*?)</script>',
            html,
            re.DOTALL,
        )
        self.assertGreaterEqual(len(blocks), 1)
        for block in blocks:
            json.loads(block)

    async def test_standalone_landing_pages_render_and_redirect(self) -> None:
        transport = httpx.ASGITransport(app=self.app)
        with patch(
            "app.classification_service.perform_classification",
            side_effect=RuntimeError("no backend"),
        ):
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                for path in STANDALONE_LANDING_PATHS:
                    with self.subTest(path=path):
                        redirect = await client.get(
                            path.rstrip("/"), follow_redirects=False
                        )
                        self.assertEqual(redirect.status_code, 301)
                        self.assertEqual(redirect.headers["location"], path)

                        head_resp = await client.head(path)
                        self.assertEqual(head_resp.status_code, 200)

                        response = await client.get(path)
                        self.assertEqual(response.status_code, 200)
                        self._assert_valid_seo_page(path, response.text)

    async def test_all_hs_chapter_detail_pages_render_and_invalid_returns_404(
        self,
    ) -> None:
        chapter_codes = list_hs_chapter_codes()
        self.assertEqual(len(chapter_codes), 99)

        transport = httpx.ASGITransport(app=self.app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            for code in chapter_codes:
                path = f"/hs-chapters/chapter-{code}/"
                with self.subTest(chapter=code):
                    response = await client.get(path)
                    self.assertEqual(response.status_code, 200)
                    self._assert_valid_seo_page(path, response.text)

            redirect = await client.get(
                "/hs-chapters/chapter-84", follow_redirects=False
            )
            self.assertEqual(redirect.status_code, 301)
            self.assertEqual(redirect.headers["location"], "/hs-chapters/chapter-84/")

            for invalid in ("/hs-chapters/chapter-00/", "/hs-chapters/chapter-abc/"):
                resp = await client.get(invalid)
                self.assertEqual(resp.status_code, 404)

    async def test_classifier_landing_pages_keep_url_via_push_url_false(self) -> None:
        transport = httpx.ASGITransport(app=self.app)
        with patch(
            "app.classification_service.perform_classification",
            side_effect=RuntimeError("no backend"),
        ):
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                for path in CLASSIFIER_LANDING_PATHS:
                    with self.subTest(path=path):
                        response = await client.get(path)
                        self.assertEqual(response.status_code, 200)
                        self.assertIn(
                            '<input type="hidden" name="push_url" value="false">',
                            response.text,
                        )

    async def test_landing_page_examples_remain_unlocked_on_fragment_fallback(
        self,
    ) -> None:
        mock_outcome = {
            "results": [
                {
                    "score": 0.91 - i * 0.05,
                    "payload": {
                        "original_id": f"8501.{i}",
                        "class_name": f"Example match {i}",
                        "definition": "Example definition.",
                    },
                }
                for i in range(4)
            ],
            "version_config": {"base_url": "https://codes.test/", "tooltip": ""},
            "version_name": "v1",
            "collection_name": "test_collection",
            "query": "example",
        }
        transport = httpx.ASGITransport(app=self.app)
        with (
            patch("app.web.RESULT_LOCK_ENABLED", True),
            patch("app.classifier_page_delivery.RESULT_LOCK_ENABLED", True),
            patch(
                "app.result_seal.RESULT_KEY_SECRET",
                "test-result-key-secret-0123456789abcdef",
            ),
            patch(
                "app.web.is_verified_google_search_crawler_request",
                new=AsyncMock(return_value=False),
            ),
            patch(
                "app.web.resolve_signed_in_caller",
                new=AsyncMock(return_value=None),
            ),
            patch(
                "app.web.lookup_rate_limit_exceeded",
                new=AsyncMock(return_value=False),
            ),
            patch(
                "app.classification_service.perform_classification",
                return_value=mock_outcome,
            ),
        ):
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                for classifier, example in (
                    ("HS", HS_EBAY_DEFAULT_EXAMPLE),
                    ("ETIM", ETIM_WHOLESALE_DEFAULT_EXAMPLE),
                ):
                    with self.subTest(classifier=classifier):
                        response = await client.get(
                            f"/{classifier}/fragment",
                            params={
                                "product_description": example,
                                "push_url": "false",
                            },
                        )
                        self.assertEqual(response.status_code, 200)
                        self.assertNotIn("data-sealed=", response.text)
                        self.assertNotIn("HX-Push-Url", response.headers)
                        self.assertNotIn("hx-swap-oob", response.text)
                        self.assertIn(f'data-share-url="/{classifier}/', response.text)

    async def test_classifier_base_pages_do_not_dump_all_sitemap_lookups(self) -> None:
        transport = httpx.ASGITransport(app=self.app)
        with patch(
            "app.classification_service.perform_classification",
            side_effect=RuntimeError("no backend"),
        ):
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                for classifier in ("HS", "CN", "UNSPSC"):
                    with self.subTest(classifier=classifier):
                        response = await client.get(f"/{classifier}/")
                        self.assertEqual(response.status_code, 200)
                        self.assertNotIn('id="all-lookups"', response.text)

    def test_sitemap_includes_dynamic_landing_pages_and_chapters_without_duplicates(
        self,
    ) -> None:
        xml_text = build_sitemap_xml()
        root = ET.fromstring(xml_text)
        locs = [el.text for el in root.iter() if el.tag.endswith("loc") and el.text]
        self.assertEqual(len(locs), len(set(locs)))
        for url in DYNAMIC_SITEMAP_URLS:
            self.assertIn(url, locs)
        for code in ("01", "77", "97", "98", "99"):
            self.assertIn(build_hs_chapters_canonical_url(code), locs)


if __name__ == "__main__":
    unittest.main()
