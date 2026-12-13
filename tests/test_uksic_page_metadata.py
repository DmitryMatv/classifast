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


def _empty_result(version: str = "UK SIC 2007") -> dict:
    version_config = CLASSIFIER_CONFIG["UK-SIC"]["versions"][version]
    return {
        "results": [],
        "version_config": dict(version_config),
        "version_name": version,
        "collection_name": version_config["collection_name"],
        "query": "test query",
    }


class UkSicPageMetadataTests(unittest.IsolatedAsyncioTestCase):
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
    def _head(html_doc: str, pattern: str) -> list[str]:
        return re.findall(pattern, html_doc[: html_doc.index("</head>")])

    async def test_base_page_names_both_editions_with_unique_meta_tags(self) -> None:
        html_doc = await self._get("/UK-SIC/")

        title = (
            "UK SIC Code Finder: UK SIC 2007 and UK SIC 2026 Code Search | Classifast"
        )
        description = (
            "Find the right UK SIC code for Companies House and ONS. "
            "Search all 731 UK SIC 2007 filing codes and the new UK SIC 2026 classification."
        )
        self.assertEqual(
            self._head(html_doc, r'<title id="page-title">([^<]*)</title>'), [title]
        )
        self.assertEqual(
            self._head(html_doc, r'property="og:title" content="([^"]*)"'), [title]
        )
        self.assertEqual(
            self._head(html_doc, r'name="twitter:title" content="([^"]*)"'), [title]
        )
        self.assertEqual(
            self._head(html_doc, r'name="description"\s+content="([^"]*)"'),
            [description],
        )
        self.assertEqual(
            self._head(html_doc, r'property="og:description"\s+content="([^"]*)"'),
            [description],
        )
        self.assertEqual(
            self._head(html_doc, r'name="twitter:description"\s+content="([^"]*)"'),
            [description],
        )
        self.assertNotIn("data-classifier-logo", html_doc)
        self.assertIn("Find UK SIC code", html_doc)
        self.assertIn('aria-label="Find UK SIC code for product description"', html_doc)
        self.assertIn("Popular UK SIC code lookups", html_doc)
        self.assertIn("UK SIC codes for Software development", html_doc)
        self.assertIn('data-classifier-type="UK SIC"', html_doc)
        self.assertIn('aria-label="UK SIC classification page"', html_doc)
        self.assertIn('/UK-SIC/fragment"', html_doc)
        self.assertIn('href="/UK-SIC/software_development/"', html_doc)
        self.assertIn("Contains public sector information licensed under the", html_doc)
        self.assertIn(
            "https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/",
            html_doc,
        )
        self.assertIn("Open Government Licence v3.0", html_doc)
        self.assertNotIn("Find UK-SIC code", html_doc)
        self.assertNotIn("Popular UK-SIC code lookups", html_doc)
        self.assertNotIn("UK-SIC codes for", html_doc)
        self.assertNotIn('data-classifier-type="UK-SIC"', html_doc)

    async def test_lookup_page_title_and_social_meta_are_unique(self) -> None:
        html_doc = await self._get("/UK-SIC/software_development/")

        expected = "UK SIC code for &#39;software development&#39;"
        expected_description = (
            "Find UK SIC category codes for SOFTWARE DEVELOPMENT. "
            "Accurate classification results in 1 second. Code search & lookup made easy."
        )
        expected_twitter_description = (
            "Find UK SIC category codes for SOFTWARE DEVELOPMENT. "
            "Accurate classification results in 1 second."
        )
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
            self._head(html_doc, r'name="description"\s+content="([^"]*)"'),
            [expected_description],
        )
        self.assertEqual(
            self._head(html_doc, r'property="og:description"\s+content="([^"]*)"'),
            [expected_description],
        )
        self.assertEqual(
            self._head(html_doc, r'name="twitter:description"\s+content="([^"]*)"'),
            [expected_twitter_description],
        )
        self.assertIn("Find UK SIC code", html_doc)
        self.assertIn('data-classifier-type="UK SIC"', html_doc)
        self.assertIn('data-classifier="UK-SIC"', html_doc)
        self.assertIn('/UK-SIC/fragment"', html_doc)
        scripts = re.findall(
            r'<script type="application/ld\+json">(.*?)</script>',
            html_doc[: html_doc.index("</head>")],
            re.DOTALL,
        )
        web_apps = [
            data
            for raw in scripts
            if (data := json.loads(raw)).get("@type") == "WebApplication"
        ]
        self.assertEqual(len(web_apps), 1)
        self.assertEqual(
            web_apps[0]["name"], "UK SIC Code for software development | Classifast"
        )
        self.assertIn("Find accurate UK SIC codes", web_apps[0]["description"])
        self.assertIn(
            "uk sic classification software development", web_apps[0]["keywords"]
        )
        self.assertNotIn("UK-SIC", web_apps[0]["name"])
        self.assertNotIn("UK-SIC", web_apps[0]["description"])
        self.assertNotIn("uk-sic", web_apps[0]["keywords"].lower())

    async def test_base_page_includes_valid_uksic_faq_json_ld(self) -> None:
        html_doc = await self._get("/UK-SIC/")
        scripts = re.findall(
            r'<script type="application/ld\+json">(.*?)</script>',
            html_doc[: html_doc.index("</head>")],
            re.DOTALL,
        )
        parsed = [json.loads(raw) for raw in scripts]
        faqs = [data for data in parsed if data.get("@type") == "FAQPage"]
        self.assertEqual(len(faqs), 1)
        questions = [item["name"] for item in faqs[0]["mainEntity"]]
        self.assertEqual(len(questions), 3)
        self.assertTrue(any("Companies House" in q for q in questions))
        self.assertTrue(
            any("UK SIC 2007" in q and "UK SIC 2026" in q for q in questions)
        )
        self.assertTrue(any("dormant" in q.lower() for q in questions))
        web_apps = [data for data in parsed if data.get("@type") == "WebApplication"]
        self.assertEqual(len(web_apps), 1)
        self.assertIn("UK SIC", web_apps[0]["name"])
        self.assertNotIn("UK-SIC", web_apps[0]["name"])
        self.assertEqual(web_apps[0]["mainEntity"]["name"], "UK SIC Classification")
        how_tos = [data for data in parsed if data.get("@type") == "HowTo"]
        self.assertEqual(len(how_tos), 1)
        self.assertEqual(
            how_tos[0]["name"], "How to find UK SIC codes using Classifast"
        )
        self.assertEqual(how_tos[0]["tool"]["name"], "Classifast UK SIC Classifier")

    async def test_version_picker_defaults_to_uk_sic_2007(self) -> None:
        html_doc = await self._get("/UK-SIC/")

        picker_match = re.search(
            r'<select name="version".*?</select>', html_doc, re.DOTALL
        )
        self.assertIsNotNone(picker_match)
        assert picker_match is not None
        options = re.findall(
            r'<option value="([^"]+)"\s*(selected)?', picker_match.group(0)
        )
        self.assertEqual(options, [("UK SIC 2007", "selected"), ("UK SIC 2026", "")])

    async def test_fragment_sets_oob_title_and_renders_edition_tooltip_and_links(
        self,
    ) -> None:
        transport = httpx.ASGITransport(app=_build_test_app())
        cases = (
            (
                "UK SIC 2007",
                "62012",
                "https://resources.companieshouse.gov.uk/sic/",
            ),
            (
                "UK SIC 2026",
                "62131",
                "https://www.ons.gov.uk/methodology/classificationsandstandards/ukstandardindustrialclassificationofeconomicactivities/uksic2026",
            ),
        )
        for version, code, expected_url in cases:
            with self.subTest(version=version):
                version_config = CLASSIFIER_CONFIG["UK-SIC"]["versions"][version]
                self.assertEqual(version_config["base_url"], expected_url)
                self.assertFalse(version_config["append_code_to_url"])
                result = {
                    "results": [
                        {
                            "score": 0.94,
                            "payload": {
                                "original_id": code,
                                "class_name": "Business and domestic software development",
                                "definition": "Computer programming activities",
                            },
                        }
                    ],
                    "version_config": dict(version_config),
                    "version_name": version,
                    "collection_name": version_config["collection_name"],
                    "query": "software development",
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
                            "/UK-SIC/fragment",
                            params={
                                "product_description": "software development",
                                "version": version,
                                "top_k": 10,
                            },
                        )

                self.assertEqual(response.status_code, 200)
                self.assertIn(
                    '<title id="page-title" hx-swap-oob="true">'
                    "UK SIC code for &#39;software development&#39;</title>",
                    response.text,
                )
                self.assertIn(version_config["tooltip"], html.unescape(response.text))
                self.assertIn('data-classifier="UK-SIC"', response.text)
                self.assertIn(
                    "official UK SIC source.", " ".join(response.text.split())
                )
                self.assertIn(f'href="{expected_url}"', response.text)
                self.assertIn(f'data-url="{expected_url}"', response.text)
                self.assertNotIn(f"{expected_url}{code}", response.text)

    async def test_navigation_homepage_footer_and_mapping_link_to_uk_sic(self) -> None:
        homepage = await self._get("/")
        mapping = await self._get("/mapping/")

        self.assertIn(
            f"Search {len(CLASSIFIER_CONFIG)} classification standards", homepage
        )
        self.assertIn("/UK-SIC/", homepage)
        normalized_homepage = " ".join(homepage.split())
        self.assertIn(
            "UK Standard Industrial Classification of Economic Activities (UK SIC)",
            normalized_homepage,
        )
        self.assertIn("/UK-SIC/", mapping)


if __name__ == "__main__":
    unittest.main()
