import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.dependencies import _asset_version_cache, asset_import_map, asset_url


class AssetUrlTests(unittest.TestCase):
    def setUp(self) -> None:
        _asset_version_cache.clear()

    def test_existing_asset_gets_content_hash_version(self) -> None:
        url = asset_url("/js/common.js")

        self.assertTrue(url.startswith("/static/js/common.js?v="))
        version = url.split("?v=")[1]
        self.assertEqual(len(version), 10)
        self.assertTrue(all(c in "0123456789abcdef" for c in version))

    def test_version_is_stable_across_calls(self) -> None:
        self.assertEqual(asset_url("/js/common.js"), asset_url("/js/common.js"))

    def test_missing_asset_falls_back_to_unversioned_url(self) -> None:
        self.assertEqual(
            asset_url("/js/does-not-exist.js"), "/static/js/does-not-exist.js"
        )

    def test_css_assets_are_versioned(self) -> None:
        url = asset_url("/css/styles.css")

        self.assertIn("?v=", url)

    def test_asset_import_map_maps_js_modules_to_versioned_urls(self) -> None:
        parsed = json.loads(str(asset_import_map()))
        imports = parsed["imports"]

        self.assertEqual(imports["/static/js/common.js"], asset_url("/js/common.js"))
        self.assertEqual(
            imports["/static/js/clerk-helpers.js"],
            asset_url("/js/clerk-helpers.js"),
        )
        self.assertIn("?v=", imports["/static/js/common.js"])
        self.assertIn("?v=", imports["/static/js/clerk-helpers.js"])

    def test_asset_import_map_returns_empty_imports_when_js_dir_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("app.dependencies._STATIC_DIR", Path(tmpdir)):
                self.assertEqual(str(asset_import_map()), '{"imports":{}}')


if __name__ == "__main__":
    unittest.main()
