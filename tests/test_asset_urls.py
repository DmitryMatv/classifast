import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import dependencies
from app.dependencies import (
    _STATIC_DIR,
    asset_module_preloads,
    asset_url,
    clear_asset_caches,
)


def _disk_path_for_static_url(url: str) -> Path:
    relative = url.removeprefix("/static/").split("?", 1)[0]
    return _STATIC_DIR / relative


class AssetUrlTests(unittest.TestCase):
    def setUp(self) -> None:
        clear_asset_caches()

    def tearDown(self) -> None:
        clear_asset_caches()

    def test_vite_entry_points_resolve_to_hashed_dist_files(self) -> None:
        cases = [
            ("/js/common.js", r"^/static/dist/js/common-[A-Za-z0-9_-]+\.js$"),
            ("/js/classifier.js", r"^/static/dist/js/classifier-[A-Za-z0-9_-]+\.js$"),
            ("/js/paywall.js", r"^/static/dist/js/paywall-[A-Za-z0-9_-]+\.js$"),
            ("/js/storefront.js", r"^/static/dist/js/storefront-[A-Za-z0-9_-]+\.js$"),
            ("/css/styles.css", r"^/static/dist/css/styles-[A-Za-z0-9_-]+\.css$"),
        ]

        for logical_path, pattern in cases:
            with self.subTest(path=logical_path):
                url = asset_url(logical_path)
                self.assertRegex(url, pattern)
                self.assertNotIn("?v=", url)
                self.assertTrue(_disk_path_for_static_url(url).is_file())

    def test_classifier_bundle_imports_exact_common_asset_url(self) -> None:
        common_url = asset_url("/js/common.js")
        classifier_url = asset_url("/js/classifier.js")
        common_basename = Path(common_url).name
        classifier_js = _disk_path_for_static_url(classifier_url).read_text(
            encoding="utf-8"
        )

        self.assertRegex(
            classifier_js,
            rf'from\s*["\']\./{re.escape(common_basename)}["\']',
        )

    def test_asset_module_preloads_returns_deduplicated_shared_chunks_without_entries(
        self,
    ) -> None:
        entry_paths = ("/js/common.js", "/js/paywall.js", "/js/classifier.js")
        entry_urls = {asset_url(path) for path in entry_paths}
        preloads = asset_module_preloads(*entry_paths)

        self.assertGreater(len(preloads), 0)
        self.assertEqual(len(preloads), len(set(preloads)))
        self.assertTrue(
            any(
                re.match(r"^/static/dist/js/clerk-helpers-[A-Za-z0-9_-]+\.js$", url)
                for url in preloads
            )
        )
        for url in preloads:
            self.assertNotIn(url, entry_urls)
            self.assertTrue(_disk_path_for_static_url(url).is_file())

    def test_asset_module_preloads_traverses_transitive_imports(self) -> None:
        common_url = asset_url("/js/common.js")
        classifier_url = asset_url("/js/classifier.js")
        preloads = asset_module_preloads("/js/classifier.js")

        self.assertIn(common_url, preloads)
        self.assertTrue(
            any("clerk-helpers-" in url for url in preloads),
            f"Expected clerk-helpers chunk in transitive preloads: {preloads}",
        )
        self.assertNotIn(classifier_url, preloads)

    def test_non_vite_static_asset_gets_content_hash_version(self) -> None:
        url = asset_url("/htmx.min.js")

        self.assertTrue(url.startswith("/static/htmx.min.js?v="))
        version = url.split("?v=")[1]
        self.assertEqual(len(version), 10)
        self.assertTrue(all(c in "0123456789abcdef" for c in version))
        self.assertEqual(url, asset_url("/htmx.min.js"))

    def test_missing_asset_falls_back_to_unversioned_url(self) -> None:
        self.assertEqual(
            asset_url("/js/does-not-exist.js"), "/static/js/does-not-exist.js"
        )

    def test_missing_manifest_falls_back_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            missing_manifest = Path(tmp_dir) / "manifest.json"
            with patch.object(dependencies, "_VITE_MANIFEST_PATH", missing_manifest):
                clear_asset_caches()

                self.assertEqual(
                    asset_module_preloads(
                        "/js/common.js", "/js/paywall.js", "/js/classifier.js"
                    ),
                    [],
                )
                self.assertEqual(asset_url("/js/common.js"), "/static/js/common.js")
                self.assertTrue(
                    asset_url("/htmx.min.js").startswith("/static/htmx.min.js?v=")
                )


if __name__ == "__main__":
    unittest.main()
