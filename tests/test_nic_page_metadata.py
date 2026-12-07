import html
import json
import re
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.classifier_config import CLASSIFIER_CONFIG
from app.usage_tracker import UsageStatus
from app.web import router
from tests.helpers import EmptyUsageRedis, build_classification_service


def _build_test_app() -> FastAPI:
    app = FastAPI()
    app.mount(
        "/static",
        StaticFiles(directory=Path(__file__).resolve().parents[1] / "app" / "static"),
        name="static",
    )
    app.include_router(router)
    app.state.classification_service = build_classification_service()
    app.state.redis_client = EmptyUsageRedis()
    return app


def _empty_result(version: str = "NIC 2008") -> dict:
    version_config = CLASSIFIER_CONFIG["NIC"]["versions"][version]
    return {
        "results": [],
        "version_config": dict(version_config),
        "version_name": version,
        "collection_name": version_config["collection_name"],
        "query": "test query",
    }


class NicPageMetadataTests(unittest.IsolatedAsyncioTestCase):
    async def _get(self, path: str) -> str:
        transport = httpx.ASGITransport(app=_build_test_app())
        with patch(
            "app.classification_service.perform_classification",
            return_value=_empty_result(),
        ):
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                response = await client.get(path)
        self.assertEqual(response.status_code, 200)
        return response.text

    @staticmethod
    def _head(html: str, pattern: str) -> list[str]:
        return re.findall(pattern, html[: html.index("</head>")])

    async def test_base_page_names_india_and_both_editions(self) -> None:
        html = await self._get("/NIC/")

        title = (
            "NIC Code Finder (India): NIC 2008 and NIC 2025 Code Search | Classifast"
        )
        description = (
            "Find the right NIC code for any business in India. "
            "Search NIC 2008 codes for Udyam and MCA forms, and the new NIC 2025 codes."
        )
        self.assertEqual(
            self._head(html, r'<title id="page-title">([^<]*)</title>'), [title]
        )
        self.assertEqual(
            self._head(html, r'property="og:title" content="([^"]*)"'), [title]
        )
        self.assertEqual(
            self._head(html, r'name="twitter:title" content="([^"]*)"'), [title]
        )
        self.assertEqual(
            self._head(html, r'name="description"\s+content="([^"]*)"'), [description]
        )
        self.assertEqual(
            self._head(html, r'property="og:description"\s+content="([^"]*)"'),
            [description],
        )
        self.assertEqual(
            self._head(html, r'name="twitter:description"\s+content="([^"]*)"'),
            [description],
        )

    async def test_lookup_page_title_and_social_meta_are_unique(self) -> None:
        html_doc = await self._get("/NIC/papad_manufacturing/")

        expected = "NIC code for &#39;papad manufacturing&#39; (India)"
        self.assertEqual(
            self._head(html_doc, r'<title id="page-title">([^<]*)</title>'),
            [expected],
        )
        self.assertEqual(
            self._head(html_doc, r'property="og:title" content="([^"]*)"'),
            [expected],
        )
        self.assertEqual(
            self._head(html_doc, r'name="twitter:title" content="([^"]*)"'),
            [expected],
        )
        self.assertEqual(
            len(self._head(html_doc, r'property="og:description"\s+content="([^"]*)"')),
            1,
        )
        self.assertEqual(
            len(
                self._head(html_doc, r'name="twitter:description"\s+content="([^"]*)"')
            ),
            1,
        )

    async def test_base_page_includes_valid_nic_faq_json_ld(self) -> None:
        html_doc = await self._get("/NIC/")
        scripts = re.findall(
            r'<script type="application/ld\+json">(.*?)</script>',
            html_doc[: html_doc.index("</head>")],
            re.DOTALL,
        )
        faqs = [
            data
            for raw in scripts
            if (data := json.loads(raw)).get("@type") == "FAQPage"
        ]
        self.assertEqual(len(faqs), 1)
        questions = [item["name"] for item in faqs[0]["mainEntity"]]
        self.assertEqual(len(questions), 3)
        self.assertTrue(any("Udyam" in q and "MCA" in q for q in questions))
        self.assertTrue(any("NIC 2008" in q and "NIC 2025" in q for q in questions))

    async def test_other_classifiers_keep_their_lookup_title(self) -> None:
        html_doc = await self._get("/ISIC/pharmacy/")

        expected = "ISIC codes for &#39;pharmacy&#39;"
        self.assertEqual(
            self._head(html_doc, r'<title id="page-title">([^<]*)</title>'),
            [expected],
        )
        self.assertEqual(
            self._head(html_doc, r'property="og:title" content="([^"]*)"'),
            [expected],
        )
        self.assertEqual(
            self._head(html_doc, r'name="twitter:title" content="([^"]*)"'),
            [expected],
        )

    async def test_version_picker_defaults_to_nic_2008(self) -> None:
        html = await self._get("/NIC/")

        picker = re.search(
            r'<select name="version".*?</select>', html, re.DOTALL
        ).group(0)
        options = re.findall(r'<option value="([^"]+)"\s*(selected)?', picker)
        self.assertEqual(options, [("NIC 2008", "selected"), ("NIC 2025", "")])

    async def test_base_page_displays_mospi_and_data_for_development_logos(
        self,
    ) -> None:
        transport = httpx.ASGITransport(app=_build_test_app())
        with patch(
            "app.classification_service.perform_classification",
            return_value=_empty_result(),
        ):
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                page = await client.get("/NIC/")
                emblem = await client.get("/static/images/cats-150.jpg")
                badge = await client.get("/static/images/image001A5QD.png")

        self.assertEqual(page.status_code, 200)
        self.assertIn('data-classifier-logo="true"', page.text)
        self.assertIn('src="http://test/static/images/cats-150.jpg"', page.text)
        self.assertIn('src="http://test/static/images/image001A5QD.png"', page.text)
        self.assertEqual(emblem.status_code, 200)
        self.assertEqual(badge.status_code, 200)

    async def test_fragment_sets_oob_title_and_renders_edition_tooltip_and_links(
        self,
    ) -> None:
        transport = httpx.ASGITransport(app=_build_test_app())
        cases = (
            ("NIC 2008", "10799", "https://www.mospi.gov.in/new-nic-2008-codefinder"),
            ("NIC 2025", "107909", "https://www.mospi.gov.in/CODEFINDER2025"),
        )
        for version, code, expected_url in cases:
            with self.subTest(version=version):
                version_config = CLASSIFIER_CONFIG["NIC"]["versions"][version]
                self.assertEqual(version_config["base_url"], expected_url)
                self.assertFalse(version_config["append_code_to_url"])
                result = {
                    "results": [
                        {
                            "score": 0.92,
                            "payload": {
                                "original_id": code,
                                "class_name": "Manufacture of papads",
                                "definition": "Manufacture of food products",
                            },
                        }
                    ],
                    "version_config": dict(version_config),
                    "version_name": version,
                    "collection_name": version_config["collection_name"],
                    "query": "papad manufacturing",
                }
                with (
                    patch(
                        "app.classification_service.perform_classification",
                        return_value=result,
                    ),
                    patch(
                        "app.web.reserve_usage",
                        new=AsyncMock(
                            return_value=UsageStatus(
                                allowed=True,
                                remaining=9,
                                limit=10,
                                is_authenticated=False,
                                is_pro=False,
                            )
                        ),
                    ),
                ):
                    async with httpx.AsyncClient(
                        transport=transport, base_url="http://test"
                    ) as client:
                        response = await client.get(
                            "/NIC/fragment",
                            params={
                                "product_description": "papad manufacturing",
                                "version": version,
                                "top_k": 10,
                            },
                        )

                self.assertEqual(response.status_code, 200)
                self.assertIn(
                    '<title id="page-title" hx-swap-oob="true">'
                    "NIC code for &#39;papad manufacturing&#39; (India)</title>",
                    response.text,
                )
                self.assertIn(version_config["tooltip"], html.unescape(response.text))
                self.assertIn(f'href="{expected_url}"', response.text)
                self.assertIn(f'data-url="{expected_url}"', response.text)
                self.assertNotIn(f"{expected_url}{code}", response.text)
