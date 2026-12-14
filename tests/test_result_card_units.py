import re
import unittest
from types import SimpleNamespace

from app.dependencies import templates


def _render_card(payload: dict, classifier_type: str = "CN") -> str:
    return templates.env.get_template("results.html").render(
        request=SimpleNamespace(url=SimpleNamespace(path=f"/{classifier_type}/")),
        query="lithium cell",
        classifier_type=classifier_type,
        results_for_query=[{"payload": payload, "score": 0.91}],
        total_request_time=0.5,
    )


def _levels(*rows: tuple[int, str, str]) -> list[dict[str, object]]:
    return [{"level": lvl, "code": code, "title": title} for lvl, code, title in rows]


def _text(fragment: str) -> str:
    return " ".join(re.sub(r"<[^>]+>", " ", fragment).split())


def _hierarchy_rows(html: str) -> list[str]:
    tree = re.search(r"<ol[^>]*>(.*?)</ol>", html, re.DOTALL)
    assert tree is not None
    return [
        _text(item)
        for item in re.findall(r"<li[^>]*>(.*?)</li>", tree.group(1), re.DOTALL)
    ]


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
        self.assertIn("Supplementary unit: p/st (Number of items)", _text(html))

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

        match = re.search(r"<h3[^>]*>(.*?)</h3>", html, re.DOTALL)
        assert match is not None
        self.assertEqual(
            match.group(1).strip(),
            "Superphosphates containing by weight ≥ 35 % of &#34;P2O5&#34; "
            "(excl. packages with a gross weight of ≤ 10 kg), length ≥ 2 m",
        )


class ResultCardHierarchyTests(unittest.TestCase):
    def test_cn_card_lists_every_level_and_preserves_export_definition(self) -> None:
        html = _render_card(
            {
                "original_id": "44034100",
                "class_name": "Dark red meranti wood in the rough",
                "definition": "Wood in the rough > Other, of tropical wood > Dark red meranti",
                "hierarchy": _levels(
                    (1, "IX", "WOOD AND ARTICLES OF WOOD; CORK"),
                    (2, "44", "WOOD AND ARTICLES OF WOOD; WOOD CHARCOAL"),
                    (3, "4403", "Wood in the rough"),
                    (4, "", "Other, of tropical wood"),
                    (5, "4403 41 00", "Dark red meranti, length >= 2 m"),
                ),
            }
        )

        self.assertEqual(
            _hierarchy_rows(html),
            [
                "Section IX Wood and articles of wood; cork",
                "Chapter 44 Wood and articles of wood; wood charcoal",
                "4403 Wood in the rough",
                "– Other, of tropical wood",
                "4403 41 00 – Dark red meranti, length ≥ 2 m",
            ],
        )
        self.assertNotIn('class="definition', html)
        self.assertIn(
            'data-definition="Wood in the rough &gt; Other, of tropical wood &gt; Dark red meranti"',
            html,
        )

    def test_nic_card_labels_divisions_and_omits_own_leaf(self) -> None:
        html = _render_card(
            {
                "original_id": "108001",
                "class_name": "Manufacture of cattle feed",
                "definition": "Manufacture of food products > Manufacture of prepared animal feeds",
                "hierarchy": _levels(
                    (1, "C", "Manufacturing"),
                    (2, "10", "Manufacture of food products"),
                    (3, "108", "Manufacture of prepared animal feeds"),
                    (4, "1080", "Manufacture of prepared animal feeds"),
                    (5, "108001", "Manufacture of cattle feed"),
                ),
            },
            classifier_type="NIC",
        )

        self.assertEqual(
            _hierarchy_rows(html),
            [
                "Section C Manufacturing",
                "Division 10 Manufacture of food products",
                "108 Manufacture of prepared animal feeds",
                "1080 Manufacture of prepared animal feeds",
            ],
        )
        self.assertEqual(html.count("code-spacer-halves"), 2)

    def test_nic_five_digit_code_has_no_spacers(self) -> None:
        html = _render_card(
            {
                "original_id": "62011",
                "class_name": "Writing, modifying, testing of computer program",
                "definition": "Computer programming, consultancy and related activities",
            },
            classifier_type="NIC",
        )

        self.assertNotIn("code-spacer-halves", html)
        self.assertIn('data-copy-original-id="62011"', html)

    def test_hierarchy_fallbacks_render_definition(self) -> None:
        cases = [
            (
                "NIC single-level hierarchy",
                "NIC",
                {
                    "original_id": "62011",
                    "class_name": "Computer programming",
                    "definition": "Computer programming activities",
                    "hierarchy": _levels((5, "62011", "Computer programming")),
                },
                "Computer programming activities",
            ),
            (
                "EMDN text hierarchy",
                "EMDN",
                {
                    "original_id": "A01030102",
                    "class_name": "EPIDURAL ANAESTHESIA NEEDLES AND KITS",
                    "definition": "NEEDLES > ANAESTHESIA NEEDLES AND KITS",
                    "hierarchy": "Category: DEVICES FOR ADMINISTRATION\nLevel 2: NEEDLES",
                },
                "NEEDLES &gt; ANAESTHESIA NEEDLES AND KITS",
            ),
            (
                "missing hierarchy",
                "CN",
                {
                    "original_id": "84829190",
                    "class_name": "Balls, needles and rollers for bearings",
                    "definition": "Ball or roller bearings > Parts",
                },
                "Ball or roller bearings &gt; Parts",
            ),
        ]
        for label, classifier_type, payload, expected in cases:
            with self.subTest(label=label):
                html = _render_card(payload, classifier_type=classifier_type)
                self.assertNotIn("data-hierarchy", html)
                self.assertIn(expected, html)

    def test_uksic_renders_hierarchy_and_formatted_notes_when_present(self) -> None:
        hierarchy = _levels(
            (1, "K", "Information and communication"),
            (2, "62", "Computer programming activities"),
            (3, "621", "Software development"),
            (4, "6213", "AI software development"),
            (5, "62131", "AI model development"),
        )
        with_notes = _render_card(
            {
                "original_id": "62131",
                "class_name": "AI model development",
                "definition": "Includes:\n- design of AI models\n- training pipelines",
                "hierarchy": hierarchy,
            },
            classifier_type="UK-SIC",
        )
        self.assertIn("data-hierarchy", with_notes)
        self.assertIn('class="definition', with_notes)
        self.assertIn(
            "<p>Includes:</p><ul><li>design of AI models</li><li>training pipelines</li></ul>",
            with_notes,
        )
        self.assertNotIn("code-spacer-halves", with_notes)
        self.assertEqual(
            _hierarchy_rows(with_notes),
            [
                "Section K Information and communication",
                "Division 62 Computer programming activities",
                "621 Software development",
                "6213 AI software development",
            ],
        )

        without_notes = _render_card(
            {
                "original_id": "62131",
                "class_name": "AI model development",
                "definition": "Computer programming activities > Software development",
                "hierarchy": hierarchy,
            },
            classifier_type="UK-SIC",
        )
        self.assertIn("data-hierarchy", without_notes)
        self.assertNotIn('class="definition', without_notes)


if __name__ == "__main__":
    unittest.main()
