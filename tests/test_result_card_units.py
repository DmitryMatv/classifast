import re
import unittest
from types import SimpleNamespace

from app.dependencies import templates


def _render_card(payload: dict) -> str:
    return templates.env.get_template("results.html").render(
        request=SimpleNamespace(url=SimpleNamespace(path="/cn")),
        query="lithium cell",
        classifier_type="CN",
        results_for_query=[{"payload": payload, "score": 0.91}],
        total_request_time=0.5,
    )


class ResultCardSupplementaryUnitTests(unittest.TestCase):
    def test_card_shows_and_exports_the_supplementary_unit(self) -> None:
        html = _render_card(
            {
                "original_id": "85076010",
                "class_name": "Individual cells of lithium-ion accumulators",
                "definition": "Electric accumulators > Lithium-ion",
                "supplementary_unit": "p/st",
                "supplementary_unit_name": "Number of items",
            }
        )

        self.assertIn('data-unit="p/st (Number of items)"', html)
        self.assertIn("Supplementary unit:", html)
        self.assertIn('<span class="text-gray-700">p/st</span> (Number of items)', html)

    def test_card_without_a_unit_shows_no_unit_line(self) -> None:
        html = _render_card(
            {
                "original_id": "84829190",
                "class_name": "Balls, needles and rollers for bearings",
                "definition": "Ball or roller bearings > Parts",
            }
        )

        self.assertNotIn("data-unit", html)
        self.assertNotIn("Supplementary unit", html)

    def test_title_shows_comparison_operators_as_symbols(self) -> None:
        html = _render_card(
            {
                "original_id": "31031100",
                "class_name": 'Superphosphates containing by weight => 35 % of "P2O5" '
                "(excl. packages with a gross weight of <= 10 kg), length >= 2 m",
                "definition": "Mineral or chemical fertilisers, phosphatic",
            }
        )

        title = re.search(r"<h3[^>]*>(.*?)</h3>", html, re.DOTALL).group(1).strip()
        self.assertEqual(
            title,
            "Superphosphates containing by weight ≥ 35 % of &#34;P2O5&#34; "
            "(excl. packages with a gross weight of ≤ 10 kg), length ≥ 2 m",
        )


if __name__ == "__main__":
    unittest.main()
