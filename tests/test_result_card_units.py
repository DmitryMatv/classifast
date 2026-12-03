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
        visible = " ".join(re.sub(r"<[^>]+>", " ", html).split())
        self.assertIn("Supplementary unit: p/st (Number of items)", visible)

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


class ResultCardHierarchyTests(unittest.TestCase):
    PAYLOAD = {
        "original_id": "44034100",
        "class_name": "Dark red meranti wood in the rough",
        "definition": "Wood in the rough > Other, of tropical wood > Dark red meranti",
        "hierarchy": [
            {"level": 1, "code": "IX", "title": "WOOD AND ARTICLES OF WOOD; CORK"},
            {
                "level": 2,
                "code": "44",
                "title": "WOOD AND ARTICLES OF WOOD; WOOD CHARCOAL",
            },
            {"level": 3, "code": "4403", "title": "Wood in the rough"},
            {"level": 4, "code": "", "title": "Other, of tropical wood"},
            {
                "level": 5,
                "code": "4403 41 00",
                "title": "Dark red meranti, length >= 2 m",
            },
        ],
    }

    @staticmethod
    def _text(fragment: str) -> str:
        return " ".join(re.sub(r"<[^>]+>", " ", fragment).split())

    def test_card_lists_every_level_with_its_code_indented_by_depth(self) -> None:
        html = _render_card(self.PAYLOAD)

        tree = re.search(r"<ol[^>]*>(.*?)</ol>", html, re.DOTALL).group(1)
        rows = []
        for item in re.findall(r"<li[^>]*>(.*?)</li>", tree, re.DOTALL):
            code, text = item.split("</span>", 1)
            indent = re.search(r"\bpl-(\d+)\b", text)
            rows.append(
                (
                    self._text(code),
                    indent.group(1) if indent else None,
                    self._text(text),
                )
            )
        self.assertEqual(
            rows,
            [
                ("Section IX", None, "Wood and articles of wood; cork"),
                ("Chapter 44", None, "Wood and articles of wood; wood charcoal"),
                ("4403", None, "Wood in the rough"),
                ("", "0", "– Other, of tropical wood"),
                ("4403 41 00", "4", "– Dark red meranti, length ≥ 2 m"),
            ],
        )
        self.assertNotIn('class="definition', html)
        # Exports keep reading the flat path.
        self.assertIn(
            'data-definition="Wood in the rough &gt; Other, of tropical wood &gt; Dark red meranti"',
            html,
        )

    def test_card_without_a_hierarchy_shows_the_definition(self) -> None:
        html = _render_card(
            {
                "original_id": "84829190",
                "class_name": "Balls, needles and rollers for bearings",
                "definition": "Ball or roller bearings > Parts",
            }
        )

        self.assertNotIn("data-hierarchy", html)
        self.assertIn("Ball or roller bearings &gt; Parts", html)


if __name__ == "__main__":
    unittest.main()
