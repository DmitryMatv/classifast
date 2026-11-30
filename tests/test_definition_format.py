import unittest

from app.dependencies import format_definition


class FormatDefinitionTests(unittest.TestCase):
    def test_single_line_definition_renders_as_one_escaped_paragraph(self) -> None:
        self.assertEqual(
            format_definition("Bolts & nuts <M8>"),
            "<p>Bolts &amp; nuts &lt;M8&gt;</p>",
        )

    def test_missing_definition_renders_nothing(self) -> None:
        self.assertEqual(format_definition(None), "")
        self.assertEqual(format_definition(""), "")

    def test_nace_note_renders_three_nested_list_levels(self) -> None:
        note = (
            "This class includes:\n"
            "- growing of cereals, e.g.:\n"
            " • wheat\n"
            " • pseudocereals, e.g.:\n"
            " ◦ quinoa\n"
            " ◦ chia\n"
            "- growing of oil seeds"
        )

        self.assertEqual(
            format_definition(note),
            "<p>This class includes:</p>"
            "<ul><li>growing of cereals, e.g.:"
            "<ul><li>wheat</li><li>pseudocereals, e.g.:"
            "<ul><li>quinoa</li><li>chia</li></ul></li></ul></li>"
            "<li>growing of oil seeds</li></ul>",
        )

    def test_isic_note_with_blank_lines_and_asterisks_keeps_one_list(self) -> None:
        note = (
            "This class includes:\n\n"
            "- raising of poultry:\n\n"
            "* fowls\n\n"
            "- production of eggs"
        )

        self.assertEqual(
            format_definition(note),
            "<p>This class includes:</p>"
            "<ul><li>raising of poultry:<ul><li>fowls</li></ul></li>"
            "<li>production of eggs</li></ul>",
        )

    def test_paragraph_after_list_closes_every_open_level(self) -> None:
        note = "Includes:\n- a\n • b\nThis class excludes:\n- c"

        self.assertEqual(
            format_definition(note),
            "<p>Includes:</p><ul><li>a<ul><li>b</li></ul></li></ul>"
            "<p>This class excludes:</p><ul><li>c</li></ul>",
        )

    def test_deep_marker_without_parent_opens_a_single_list(self) -> None:
        self.assertEqual(
            format_definition("e.g.:\n◦ quinoa"),
            "<p>e.g.:</p><ul><li>quinoa</li></ul>",
        )

    def test_consecutive_parentless_bullets_stay_siblings(self) -> None:
        self.assertEqual(
            format_definition("Includes:\n* fowls\n* ducks"),
            "<p>Includes:</p><ul><li>fowls</li><li>ducks</li></ul>",
        )
        self.assertEqual(
            format_definition("e.g.:\n◦ quinoa\n◦ amaranth\n◦ chia"),
            "<p>e.g.:</p><ul><li>quinoa</li><li>amaranth</li><li>chia</li></ul>",
        )

    def test_parentless_bullets_keep_their_relative_nesting(self) -> None:
        self.assertEqual(
            format_definition("• grains:\n◦ quinoa\n• pulses"),
            "<ul><li>grains:<ul><li>quinoa</li></ul></li><li>pulses</li></ul>",
        )

    def test_repeated_marker_nests_one_level_deeper(self) -> None:
        note = "- insurance:\n- - credit insurance\n- - legal expenses insurance\n- reinsurance"

        self.assertEqual(
            format_definition(note),
            "<ul><li>insurance:"
            "<ul><li>credit insurance</li><li>legal expenses insurance</li></ul></li>"
            "<li>reinsurance</li></ul>",
        )

    def test_unspaced_repeated_marker_nests_one_level_deeper(self) -> None:
        note = "- maintenance of:\n* parks for:\n** housing\n** schools\n* greenery"

        self.assertEqual(
            format_definition(note),
            "<ul><li>maintenance of:<ul><li>parks for:"
            "<ul><li>housing</li><li>schools</li></ul></li>"
            "<li>greenery</li></ul></li></ul>",
        )

    def test_lowercase_line_inside_a_list_continues_the_item(self) -> None:
        note = (
            "- services:\n"
            "• exploration, e.g. traditional prospecting\n"
            "methods at prospective sites\n"
            "• drilling\n"
            "This class excludes:\n"
            "- mining"
        )

        self.assertEqual(
            format_definition(note),
            "<ul><li>services:<ul>"
            "<li>exploration, e.g. traditional prospecting methods at prospective sites</li>"
            "<li>drilling</li></ul></li></ul>"
            "<p>This class excludes:</p><ul><li>mining</li></ul>",
        )

    def test_lowercase_line_continues_the_paragraph(self) -> None:
        note = (
            "This class includes plant propagation, including cuttings and\n"
            "seedlings for grafting.\n"
            "It excludes forestry."
        )

        self.assertEqual(
            format_definition(note),
            "<p>This class includes plant propagation, including cuttings and"
            " seedlings for grafting.</p><p>It excludes forestry.</p>",
        )

    def test_bullet_text_is_escaped(self) -> None:
        self.assertEqual(
            format_definition("- <script>x</script>"),
            "<ul><li>&lt;script&gt;x&lt;/script&gt;</li></ul>",
        )
