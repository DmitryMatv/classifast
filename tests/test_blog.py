import tempfile
import unittest
import xml.etree.ElementTree as ET
from datetime import date
from html.parser import HTMLParser
from pathlib import Path
from unittest.mock import patch

import httpx

from app.blog_store import (
    _load_posts_cached,
    build_blog_canonical_url,
    get_blog_post,
    list_blog_posts,
    validate_blog_posts,
)
from app.cache_profiles import STATIC_MEDIA, STATIC_TEXT, build_cache_headers
from app.main import app as main_app
from tests.helpers import build_web_test_app

SAMPLE_POST_MD = """---
slug: hs-code-lookup-tools
title: Best HS Code Lookup Tools | Classifast
h1: Best HS Code Lookup Tools
description: Compare verified HS code lookup tools by workflow and pricing.
date: 2026-12-16
---
Try [Classifast](/HS/) to find **bold** codes fast.

| Tool | Coverage |
| --- | --- |
| [Classifast](/HS/) | HS, HTS, CN |
"""

OLDER_POST_MD = """---
slug: what-is-hs-code
title: What is an HS code? | Classifast
h1: What is an HS code?
description: Learn how the 6-digit Harmonized System works.
date: 2026-12-10
---
# What is an HS code?

An HS code organizes traded merchandise into six digits.
"""


class BlogStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        _load_posts_cached.cache_clear()

    def test_loads_posts_newest_first_and_skips_drafts_and_ignored_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            blog_dir = Path(tmpdir)
            (blog_dir / "hs-code-lookup-tools.md").write_text(
                SAMPLE_POST_MD, encoding="utf-8"
            )
            (blog_dir / "what-is-hs-code.md").write_text(
                OLDER_POST_MD, encoding="utf-8"
            )
            (blog_dir / "_ignored.md").write_text("# Ignored\n", encoding="utf-8")
            (blog_dir / "README.md").write_text("# Readme\n", encoding="utf-8")
            (blog_dir / "draft.md").write_text(
                "---\ndraft: true\ntitle: Draft\n---\nHidden.\n", encoding="utf-8"
            )

            posts = list_blog_posts(blog_dir)
            self.assertEqual(
                [p.slug for p in posts],
                ["hs-code-lookup-tools", "what-is-hs-code"],
            )
            self.assertEqual(posts[0].published_at, date(2026, 12, 16))
            self.assertIn("<table>", str(posts[0].body_html))
            self.assertNotIn("<h1>", str(posts[1].body_html))

    def test_handles_plain_markdown_and_escapes_raw_html(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            blog_dir = Path(tmpdir)
            (blog_dir / "plain-guide.md").write_text(
                "# Plain Guide\n\n<script>alert(1)</script>\n", encoding="utf-8"
            )

            post = get_blog_post("plain-guide", blog_dir)
            assert post is not None
            self.assertEqual(post.h1, "Plain Guide")
            self.assertEqual(post.title, "Plain Guide | Classifast")
            self.assertNotIn("<script>", str(post.body_html))
            self.assertIn("&lt;script&gt;", str(post.body_html))

    def test_extracts_commonmark_h1_preserving_hashes_and_stripping_inline_markup(
        self,
    ) -> None:
        cases = [
            ("csharp.md", "# C#\n\nBody.\n", "C#"),
            ("guide.md", "# Guide ###\n\nBody.\n", "Guide"),
            ("hs-bold.md", "# **HS** codes\n\nBody.\n", "HS codes"),
            ("hs-code-link.md", "# `HS` [codes](/HS/) ###\n\nBody.\n", "HS codes"),
            ("empty-fm.md", "---\n---\n# Actual Heading\n\nBody.\n", "Actual Heading"),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            blog_dir = Path(tmpdir)
            for filename, content, expected_h1 in cases:
                with self.subTest(filename=filename):
                    (blog_dir / filename).write_text(content, encoding="utf-8")
                    post = get_blog_post(Path(filename).stem, blog_dir)
                    assert post is not None
                    self.assertEqual(post.h1, expected_h1)
                    self.assertEqual(post.title, f"{expected_h1} | Classifast")
                    self.assertNotIn("<h1>", str(post.body_html))
                    self.assertIn("<p>Body.</p>", str(post.body_html))

    def test_duplicate_slugs_fail_validation_without_crashing_reads(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            blog_dir = Path(tmpdir)
            (blog_dir / "first.md").write_text(
                "---\nslug: same-slug\n---\n# First\n", encoding="utf-8"
            )
            (blog_dir / "second.md").write_text(
                "---\nslug: same-slug\n---\n# Second\n", encoding="utf-8"
            )

            with self.assertLogs("app.blog_store", level="ERROR") as logs:
                posts = list_blog_posts(blog_dir)
            self.assertEqual([p.slug for p in posts], ["same-slug"])
            self.assertTrue(any("same-slug" in msg for msg in logs.output))

            with self.assertRaises(ValueError) as ctx:
                validate_blog_posts(blog_dir)
            self.assertIn("same-slug", str(ctx.exception))
            self.assertIn("first.md", str(ctx.exception))
            self.assertIn("second.md", str(ctx.exception))

    def test_repo_blog_directory_loads_without_duplicate_slugs(self) -> None:
        validate_blog_posts()

    def test_rewrites_relative_markdown_image_srcs_preserving_encoding_and_parts(
        self,
    ) -> None:
        md = (
            "# Post\n\n"
            "![chart](chart.png)\n\n"
            "![diagram](./images/diagram.svg#view)\n\n"
            "![versioned](images/chart.svg?v=2#top)\n\n"
            "![spaced](chart%20one.png)\n\n"
            "![static](/static/images/preview.png)\n\n"
            "![protocol-rel](//cdn.example.com/a.png)\n\n"
            "![remote](https://example.com/a.png)\n"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            blog_dir = Path(tmpdir)
            (blog_dir / "post.md").write_text(md, encoding="utf-8")
            post = get_blog_post("post", blog_dir)
            assert post is not None
            rendered = str(post.body_html)
            self.assertIn('src="/blog/assets/chart.png"', rendered)
            self.assertIn('src="/blog/assets/images/diagram.svg#view"', rendered)
            self.assertIn('src="/blog/assets/images/chart.svg?v=2#top"', rendered)
            self.assertIn('src="/blog/assets/chart%20one.png"', rendered)
            self.assertNotIn("%2520", rendered)
            self.assertIn('src="/static/images/preview.png"', rendered)
            self.assertIn('src="//cdn.example.com/a.png"', rendered)
            self.assertIn('src="https://example.com/a.png"', rendered)


class BlogRouteTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = build_web_test_app(with_state=False)

    def setUp(self) -> None:
        _load_posts_cached.cache_clear()

    async def _request(
        self,
        method: str,
        path: str,
        *,
        app_instance=None,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        transport = httpx.ASGITransport(app=app_instance or self.app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
            follow_redirects=False,
        ) as client:
            return await client.request(method, path, headers=headers)

    async def test_blog_routes_redirects_and_headers(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            blog_dir = Path(tmpdir)
            (blog_dir / "hs-code-lookup-tools.md").write_text(
                SAMPLE_POST_MD, encoding="utf-8"
            )

            with patch("app.blog_store.DEFAULT_BLOG_DIR", blog_dir):
                self.assertEqual(
                    (await self._request("GET", "/blog")).headers["location"], "/blog/"
                )

                index = await self._request("GET", "/blog/")
                self.assertEqual(index.status_code, 200)
                self.assertEqual(
                    index.headers["Link"],
                    '<https://classifast.com/blog/>; rel="canonical"',
                )
                self.assertIn("Best HS Code Lookup Tools", index.text)

                self.assertEqual(
                    (await self._request("GET", "/blog/hs-code-lookup-tools")).headers[
                        "location"
                    ],
                    "/blog/hs-code-lookup-tools/",
                )
                self.assertEqual(
                    (await self._request("GET", "/blog/HS-Code-Lookup-Tools/")).headers[
                        "location"
                    ],
                    "/blog/hs-code-lookup-tools/",
                )

                post = await self._request("GET", "/blog/hs-code-lookup-tools/")
                self.assertEqual(post.status_code, 200)
                self.assertEqual(
                    post.headers["Link"],
                    f'<{build_blog_canonical_url("hs-code-lookup-tools")}>; rel="canonical"',
                )
                self.assertIn('"@type": "BlogPosting"', post.text)
                self.assertIn("<strong>bold</strong>", post.text)
                self.assertNotIn("&lt;strong&gt;", post.text)

                head = await self._request("HEAD", "/blog/hs-code-lookup-tools/")
                self.assertEqual(head.status_code, 200)

                self.assertEqual(
                    (await self._request("GET", "/blog/missing/")).status_code, 404
                )

    async def test_blog_index_empty_state_and_homepage_link(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            blog_dir = Path(tmpdir)
            with patch("app.blog_store.DEFAULT_BLOG_DIR", blog_dir):
                empty = await self._request("GET", "/blog/")
                self.assertEqual(empty.status_code, 200)
                self.assertIn("No articles published yet", empty.text)

                home_empty = await self._request("GET", "/")
                self.assertIn("https://blog.classifast.com", home_empty.text)
                self.assertNotIn('href="http://testserver/blog/"', home_empty.text)

                (blog_dir / "hs-code-lookup-tools.md").write_text(
                    SAMPLE_POST_MD, encoding="utf-8"
                )
                home_with_posts = await self._request("GET", "/")
                self.assertIn('href="http://testserver/blog/"', home_with_posts.text)
                self.assertNotIn("https://blog.classifast.com", home_with_posts.text)

    async def test_homepage_survives_duplicate_blog_slugs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            blog_dir = Path(tmpdir)
            (blog_dir / "a.md").write_text(
                "---\nslug: dup\n---\n# A\n", encoding="utf-8"
            )
            (blog_dir / "b.md").write_text(
                "---\nslug: dup\n---\n# B\n", encoding="utf-8"
            )
            with patch("app.blog_store.DEFAULT_BLOG_DIR", blog_dir):
                with self.assertLogs("app.blog_store", level="ERROR"):
                    home = await self._request("GET", "/")
                self.assertEqual(home.status_code, 200)

    async def test_serves_blog_assets_and_blocks_markdown_or_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            blog_dir = Path(tmpdir)
            (blog_dir / "post.md").write_text(SAMPLE_POST_MD, encoding="utf-8")
            (blog_dir / ".gitkeep").write_text("", encoding="utf-8")
            img_dir = blog_dir / "images"
            img_dir.mkdir()
            (img_dir / "chart.png").write_bytes(b"\x89PNG\r\n\x1a\n")
            (blog_dir / "chart one.png").write_bytes(b"\x89PNG\r\n\x1a\n")

            with patch("app.blog_store.DEFAULT_BLOG_DIR", blog_dir):
                ok = await self._request("GET", "/blog/assets/images/chart.png")
                self.assertEqual(ok.status_code, 200)
                self.assertEqual(ok.content, b"\x89PNG\r\n\x1a\n")
                for name, value in build_cache_headers(STATIC_MEDIA).items():
                    self.assertEqual(ok.headers[name], value)
                self.assertEqual(ok.headers["Cache-Tag"], "static-files")

                spaced = await self._request("GET", "/blog/assets/chart%20one.png")
                self.assertEqual(spaced.status_code, 200)
                self.assertEqual(spaced.headers["Cache-Tag"], "static-files")

                head = await self._request("HEAD", "/blog/assets/images/chart.png")
                self.assertEqual(head.status_code, 200)
                self.assertEqual(head.headers["Cache-Tag"], "static-files")

                for blocked in (
                    "/blog/assets/post.md",
                    "/blog/assets/.gitkeep",
                    "/blog/assets/../requirements.txt",
                    "/blog/assets/missing.png",
                ):
                    with self.subTest(path=blocked):
                        resp = await self._request("GET", blocked)
                        self.assertEqual(resp.status_code, 404)

    async def test_published_blog_posts_and_media_images_are_served(self) -> None:
        class ImgCollector(HTMLParser):
            def __init__(self) -> None:
                super().__init__()
                self.imgs: list[dict[str, str | None]] = []

            def handle_starttag(
                self, tag: str, attrs: list[tuple[str, str | None]]
            ) -> None:
                if tag == "img":
                    self.imgs.append(dict(attrs))

        posts = list_blog_posts()
        self.assertTrue(posts)

        media_srcs_checked = 0
        for post in posts:
            with self.subTest(slug=post.slug):
                resp = await self._request("GET", f"/blog/{post.slug}/")
                self.assertEqual(resp.status_code, 200)

                parser = ImgCollector()
                parser.feed(resp.text)
                for attrs in parser.imgs:
                    src = attrs.get("src") or ""
                    if not src.startswith("/media/"):
                        continue
                    media_srcs_checked += 1
                    self.assertTrue(attrs.get("width"))
                    self.assertTrue(attrs.get("height"))
                    media_resp = await self._request("GET", src)
                    self.assertEqual(media_resp.status_code, 200)
                    for name, value in build_cache_headers(STATIC_MEDIA).items():
                        self.assertEqual(media_resp.headers[name], value)
                    self.assertEqual(media_resp.headers["Cache-Tag"], "static-files")

        self.assertGreaterEqual(media_srcs_checked, 2)

    async def test_sitemap_includes_blog_urls_only_when_posts_exist(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            blog_dir = Path(tmpdir)
            with patch("app.blog_store.DEFAULT_BLOG_DIR", blog_dir):
                empty_sitemap = await self._request(
                    "GET", "/sitemap.xml", app_instance=main_app
                )
                self.assertNotIn("https://classifast.com/blog/", empty_sitemap.text)

                (blog_dir / "hs-code-lookup-tools.md").write_text(
                    SAMPLE_POST_MD, encoding="utf-8"
                )
                response = await self._request(
                    "GET",
                    "/sitemap.xml",
                    app_instance=main_app,
                    headers={"Accept-Encoding": "gzip"},
                )

            self.assertEqual(response.status_code, 200)
            self.assertNotIn("Content-Encoding", response.headers)
            for name, value in build_cache_headers(STATIC_TEXT).items():
                self.assertEqual(response.headers[name], value)

            root = ET.fromstring(response.text)
            ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
            locs = {
                loc.text
                for loc in root.findall("sm:url/sm:loc", ns)
                if loc.text is not None
            }
            self.assertIn("https://classifast.com/blog/", locs)
            self.assertIn("https://classifast.com/blog/hs-code-lookup-tools/", locs)

    async def test_google_fonts_are_non_blocking_and_have_no_dead_preconnects(
        self,
    ) -> None:
        class LinkCollector(HTMLParser):
            def __init__(self) -> None:
                super().__init__()
                self.in_noscript = False
                self.links: list[tuple[bool, dict[str, str | None]]] = []

            def handle_starttag(
                self, tag: str, attrs: list[tuple[str, str | None]]
            ) -> None:
                if tag == "noscript":
                    self.in_noscript = True
                elif tag == "link":
                    self.links.append((self.in_noscript, dict(attrs)))

            def handle_endtag(self, tag: str) -> None:
                if tag == "noscript":
                    self.in_noscript = False

        def collect_links(html: str) -> list[tuple[bool, dict[str, str | None]]]:
            parser = LinkCollector()
            parser.feed(html)
            return parser.links

        blog_response = await self._request("GET", "/blog/")
        self.assertEqual(blog_response.status_code, 200)
        blog_links = collect_links(blog_response.text)

        font_href = (
            "https://fonts.googleapis.com/css2?"
            "family=Inter:wght@400;500;600;700&"
            "family=JetBrains+Mono:wght@400;600&display=swap"
        )
        font_links = [
            (in_noscript, attrs)
            for in_noscript, attrs in blog_links
            if attrs.get("href") == font_href
        ]
        self.assertIn(
            (False, {"rel": "preload", "as": "style", "href": font_href}),
            font_links,
        )
        self.assertIn(
            (
                False,
                {
                    "href": font_href,
                    "rel": "stylesheet",
                    "media": "print",
                    "onload": "this.onload=null;this.media='all'",
                },
            ),
            font_links,
        )
        self.assertIn(
            (True, {"href": font_href, "rel": "stylesheet"}),
            font_links,
        )

        blocking_font_links = [
            attrs
            for in_noscript, attrs in blog_links
            if not in_noscript
            and attrs.get("rel") == "stylesheet"
            and "fonts.googleapis.com" in (attrs.get("href") or "")
            and attrs.get("media") != "print"
        ]
        self.assertEqual(blocking_font_links, [])

        home_response = await self._request("GET", "/")
        self.assertEqual(home_response.status_code, 200)

        templates_dir = Path(__file__).resolve().parents[1] / "app" / "templates"
        template_files = sorted(templates_dir.glob("*.html"))
        self.assertTrue(template_files)

        sources = [
            ("/blog/", blog_response.text),
            ("/", home_response.text),
            *((path.name, path.read_text(encoding="utf-8")) for path in template_files),
        ]
        dead_hosts = ("fonts.googleapis.com", "fonts.gstatic.com")
        for label, html in sources:
            with self.subTest(source=label):
                dead_preconnects = [
                    attrs
                    for _, attrs in collect_links(html)
                    if attrs.get("rel") == "preconnect"
                    and any(host in (attrs.get("href") or "") for host in dead_hosts)
                ]
                self.assertEqual(dead_preconnects, [])


if __name__ == "__main__":
    unittest.main()
