"""Helpers and verified reference metadata for the HS 2022 Chapter Reference Index.

Reuses chapter titles, sections, special chapters, and EUDR mappings from
``app.hs_structure_data`` as the single source of truth. WCO document reference
codes and official URLs come from the fetched WCO HS Nomenclature 2022 Edition
Table of Contents and EU/UK/EUDR official documentation.
"""

from __future__ import annotations

from typing import Any

from .hs_structure_data import (
    EUDR_COMMODITIES,
    EUDR_OVERVIEW_URL,
    SPECIAL_CHAPTERS,
    WCO_HS_2022_CHAPTERS,
    WCO_HS_2022_SECTIONS,
)

WCO_HS_2022_TOC_URL = (
    "https://www.wcoomd.org/en/topics/nomenclature/instrument-and-tools/"
    "hs-nomenclature-2022-edition/hs-nomenclature-2022-edition.aspx"
)
WCO_HS_OVERVIEW_URL = (
    "https://www.wcoomd.org/en/topics/nomenclature/overview/"
    "what-is-the-harmonized-system.aspx"
)
EU_CN_OVERVIEW_URL = (
    "https://taxation-customs.ec.europa.eu/customs/"
    "common-customs-tariff-cct/tariff-classification-goods/"
    "combined-nomenclature_en"
)
UK_TRADE_TARIFF_URL = "https://www.trade-tariff.service.gov.uk/find_commodity"

# Verified verbatim from the fetched WCO HS Nomenclature 2022 Table of Contents.
WCO_SECTION_NOTE_REFS: dict[str, str] = {
    "I": "0100-2022E",
    "II": "0200-2022E",
    "IV": "0400-2022E",
    "VI": "0600-2022E",
    "VII": "0700-2022E",
    "XI": "1100-2022E",
    "XV": "1500-2022E",
    "XVI": "1600-2022E",
    "XVII": "1700-2022E",
}

# Verified verbatim from the fetched WCO HS Nomenclature 2022 Table of Contents.
# Note: WCO's TOC lists "0315-02022E" for Chapter 15 and "08xx-2022E" for
# Chapters 44-49 (Sections IX and X).
WCO_CHAPTER_DOC_REFS: dict[str, str] = {
    "01": "0101-2022E",
    "02": "0102-2022E",
    "03": "0103-2022E",
    "04": "0104-2022E",
    "05": "0105-2022E",
    "06": "0206-2022E",
    "07": "0207-2022E",
    "08": "0208-2022E",
    "09": "0209-2022E",
    "10": "0210-2022E",
    "11": "0211-2022E",
    "12": "0212-2022E",
    "13": "0213-2022E",
    "14": "0214-2022E",
    "15": "0315-02022E",
    "16": "0416-2022E",
    "17": "0417-2022E",
    "18": "0418-2022E",
    "19": "0419-2022E",
    "20": "0420-2022E",
    "21": "0421-2022E",
    "22": "0422-2022E",
    "23": "0423-2022E",
    "24": "0424-2022E",
    "25": "0525-2022E",
    "26": "0526-2022E",
    "27": "0527-2022E",
    "28": "0628-2022E",
    "29": "0629-2022E",
    "30": "0630-2022E",
    "31": "0631-2022E",
    "32": "0632-2022E",
    "33": "0633-2022E",
    "34": "0634-2022E",
    "35": "0635-2022E",
    "36": "0636-2022E",
    "37": "0637-2022E",
    "38": "0638-2022E",
    "39": "0739-2022E",
    "40": "0740-2022E",
    "41": "0841-2022E",
    "42": "0842-2022E",
    "43": "0843-2022E",
    "44": "0844-2022E",
    "45": "0845-2022E",
    "46": "0846-2022E",
    "47": "0847-2022E",
    "48": "0848-2022E",
    "49": "0849-2022E",
    "50": "1150-2022E",
    "51": "1151-2022E",
    "52": "1152-2022E",
    "53": "1153-2022E",
    "54": "1154-2022E",
    "55": "1155-2022E",
    "56": "1156-2022E",
    "57": "1157-2022E",
    "58": "1158-2022E",
    "59": "1159-2022E",
    "60": "1160-2022E",
    "61": "1161-2022E",
    "62": "1162-2022E",
    "63": "1163-2022E",
    "64": "1264-2022E",
    "65": "1265-2022E",
    "66": "1266-2022E",
    "67": "1267-2022E",
    "68": "1368-2022E",
    "69": "1369-2022E",
    "70": "1370-2022E",
    "71": "1471-2022E",
    "72": "1572-2022E",
    "73": "1573-2022E",
    "74": "1574-2022E",
    "75": "1575-2022E",
    "76": "1576-2022E",
    "77": "1577-2022E",
    "78": "1578-2022E",
    "79": "1579-2022E",
    "80": "1580-2022E",
    "81": "1581-2022E",
    "82": "1582-2022E",
    "83": "1583-2022E",
    "84": "1684-2022E",
    "85": "1685-2022E",
    "86": "1786-2022E",
    "87": "1787-2022E",
    "88": "1788-2022E",
    "89": "1789-2022E",
    "90": "1890-2022E",
    "91": "1891-2022E",
    "92": "1892-2022E",
    "93": "1993-2022E",
    "94": "2094-2022E",
    "95": "2095-2022E",
    "96": "2096-2022E",
    "97": "2197-2022E",
}

EUDR_APPLICATION_DATES: tuple[dict[str, str], ...] = (
    {
        "date": "30 December 2026",
        "scope": "Medium and large operators, plus micro and small enterprises already covered by the EU Timber Regulation (EUTR).",
    },
    {
        "date": "30 June 2027",
        "scope": "Micro and small enterprises (SMEs) not already covered by EUTR.",
    },
    {
        "date": "30 December 2027",
        "scope": "Products newly added to Annex I scope through the Delegated Act.",
    },
)

HIERARCHY_EXAMPLE_STEPS: tuple[dict[str, str], ...] = (
    {
        "digits": "2 digits",
        "level": "HS Chapter",
        "code": "18",
        "description": "Cocoa and cocoa preparations",
        "scope": "WCO Harmonized System",
    },
    {
        "digits": "4 digits",
        "level": "HS Heading",
        "code": "1806",
        "description": "Chocolate and other food preparations containing cocoa",
        "scope": "WCO Harmonized System",
    },
    {
        "digits": "6 digits",
        "level": "HS Subheading",
        "code": "1806 10",
        "description": "Cocoa powder, containing added sugar or sweetening matter",
        "scope": "WCO international base",
    },
    {
        "digits": "8 digits",
        "level": "EU CN Subheading",
        "code": "1806 10 15",
        "description": "Containing no sucrose or containing less than 5% by weight of sucrose (including invert sugar expressed as sucrose) or isoglucose expressed as sucrose",
        "scope": "EU Combined Nomenclature",
    },
)

_ALL_CHAPTER_CODES: tuple[str, ...] = tuple(f"{n:02d}" for n in range(1, 100))
_CHAPTER_CODE_SET: frozenset[str] = frozenset(_ALL_CHAPTER_CODES)

_SECTIONS_BY_ROMAN: dict[str, dict[str, Any]] = {
    sec["roman"]: sec for sec in WCO_HS_2022_SECTIONS
}

_EUDR_BY_CHAPTER: dict[str, list[dict[str, Any]]] = {}
for _item in EUDR_COMMODITIES:
    for _ch in _item["chapters"]:
        _EUDR_BY_CHAPTER.setdefault(_ch, []).append(_item)


def list_hs_chapter_codes() -> tuple[str, ...]:
    """Return all 99 zero-padded chapter codes ('01'..'99')."""
    return _ALL_CHAPTER_CODES


def is_valid_hs_chapter_code(chapter_code: str) -> bool:
    """Return True when chapter_code is an exact two-digit code in 01..99."""
    return chapter_code in _CHAPTER_CODE_SET


def build_hs_chapters_canonical_url(chapter_code: str | None = None) -> str:
    """Build the canonical URL for the hub or a single chapter reference page."""
    if chapter_code is None:
        return "https://classifast.com/hs-chapters/"
    return f"https://classifast.com/hs-chapters/chapter-{chapter_code}/"


_TRAILING_STOPWORDS = frozenset(
    {"and", "or", "of", "the", "for", "with", "not", "in", "to", "a", "an", "other"}
)


def _truncate_title_fragment(text: str, max_len: int) -> str:
    cleaned = text.strip().rstrip(".,;:")
    if len(cleaned) <= max_len:
        return cleaned
    head = cleaned[:max_len].rstrip()
    last_space = head.rfind(" ")
    if last_space >= max_len // 2:
        head = head[:last_space]
    head = head.rstrip(".,;:(")
    words = head.split()
    while len(words) > 1 and words[-1].lower().strip(".,;:(") in _TRAILING_STOPWORDS:
        words.pop()
    return " ".join(words).rstrip(".,;:(")


def build_chapter_page_title(chapter_code: str, official_title: str) -> str:
    """Build a unique <= 60-character HTML title with the Classifast suffix."""
    prefix = f"HS Code Chapter {chapter_code}: "
    suffix = " | Classifast"
    budget = 60 - len(prefix) - len(suffix)
    short_title = _truncate_title_fragment(official_title, budget)
    if chapter_code == "98":
        short_title = "EU CN Special Coding (98)"
    elif chapter_code == "99":
        short_title = "EU CN Special Coding (99)"
    elif chapter_code == "77":
        short_title = "Reserved for Future Use"
    return f"{prefix}{short_title}{suffix}"


def _build_chapter_meta_description(
    chapter_code: str,
    official_title: str,
    section_roman: str,
    doc_ref: str,
    is_reserved: bool,
    is_special: bool,
    eudr_commodities: list[dict[str, Any]],
) -> str:
    if is_reserved:
        desc = (
            f"HS Code Chapter {chapter_code} (Section {section_roman}, WCO doc {doc_ref}) "
            "is reserved for possible future use in WCO HS 2022. "
            "Verify codes and jump to HS6, CN8, and HTS10 lookups."
        )
    elif is_special:
        desc = (
            f"HS Code Chapter {chapter_code} is an EU Combined Nomenclature special "
            "coding chapter outside WCO HS 01-97. Check official rules and jump to "
            "HS6, CN8, or HTS10."
        )
    else:
        eudr_note = ""
        if eudr_commodities:
            names = ", ".join(item["commodity"] for item in eudr_commodities)
            eudr_note = f" EUDR: {names}."
        suffix = (
            f" (Section {section_roman}, ref {doc_ref}).{eudr_note} "
            "Copy the code and jump to HS6, CN8, and HTS10 lookups."
        )
        prefix = f"HS Code Chapter {chapter_code}: "
        budget = 160 - len(prefix) - len(suffix)
        short = _truncate_title_fragment(official_title, max(20, budget))
        desc = f"{prefix}{short}{suffix}"
    if len(desc) < 120:
        desc += " Official WCO HS 2022 reference."
    if len(desc) > 160:
        desc = _truncate_title_fragment(desc, 159)
    return desc


def _build_chapter_entry(chapter_code: str) -> dict[str, Any]:
    eudr_matches = _EUDR_BY_CHAPTER.get(chapter_code, [])
    if chapter_code in WCO_HS_2022_CHAPTERS:
        raw = WCO_HS_2022_CHAPTERS[chapter_code]
        section_roman = str(raw["section"])
        section = _SECTIONS_BY_ROMAN[section_roman]
        is_reserved = bool(raw.get("reserved", False))
        is_special = False
        official_title = str(raw["title"])
        doc_ref = WCO_CHAPTER_DOC_REFS[chapter_code]
        section_note_ref = WCO_SECTION_NOTE_REFS.get(section_roman, "")
        special_note = ""
    else:
        spec = SPECIAL_CHAPTERS[chapter_code]
        section_roman = ""
        section = None
        is_reserved = False
        is_special = True
        official_title = spec["title"]
        doc_ref = ""
        section_note_ref = ""
        special_note = spec["note"]

    return {
        "code": chapter_code,
        "slug": f"chapter-{chapter_code}",
        "url": f"/hs-chapters/chapter-{chapter_code}/",
        "title": official_title,
        "sectionRoman": section_roman,
        "sectionRange": section["range"] if section else "98-99",
        "sectionTitle": section["title"]
        if section
        else "EU CN / national special coding system",
        "docRef": doc_ref,
        "sectionNoteRef": section_note_ref,
        "isReserved": is_reserved,
        "isSpecial": is_special,
        "specialNote": special_note,
        "eudrCommodities": eudr_matches,
        "eudrNames": [item["commodity"] for item in eudr_matches],
    }


def get_hs_chapters_index() -> dict[str, Any]:
    """Return structured hub data for all 21 WCO sections, 97 chapters, and special 98-99."""
    chapters_by_section: dict[str, list[dict[str, Any]]] = {}
    all_chapters: list[dict[str, Any]] = []

    for code in _ALL_CHAPTER_CODES:
        entry = _build_chapter_entry(code)
        all_chapters.append(entry)
        if entry["sectionRoman"]:
            chapters_by_section.setdefault(entry["sectionRoman"], []).append(entry)

    sections: list[dict[str, Any]] = []
    for sec in WCO_HS_2022_SECTIONS:
        roman = str(sec["roman"])
        sections.append(
            {
                "roman": roman,
                "range": sec["range"],
                "title": sec["title"],
                "noteRef": WCO_SECTION_NOTE_REFS.get(roman, ""),
                "chapters": chapters_by_section.get(roman, []),
            }
        )

    special_chapters = [entry for entry in all_chapters if entry["isSpecial"]]

    return {
        "sections": sections,
        "specialChapters": special_chapters,
        "allChapters": all_chapters,
        "totalChapters": len(all_chapters),
        "hierarchySteps": list(HIERARCHY_EXAMPLE_STEPS),
        "eudrApplicationDates": list(EUDR_APPLICATION_DATES),
        "eudrOverviewUrl": EUDR_OVERVIEW_URL,
        "wcoTocUrl": WCO_HS_2022_TOC_URL,
        "wcoOverviewUrl": WCO_HS_OVERVIEW_URL,
        "euCnUrl": EU_CN_OVERVIEW_URL,
        "ukTariffUrl": UK_TRADE_TARIFF_URL,
    }


def get_hs_chapter_detail(chapter_code: str) -> dict[str, Any] | None:
    """Return complete detail context for a single chapter ('01'..'99'), or None."""
    if not is_valid_hs_chapter_code(chapter_code):
        return None

    chapter = _build_chapter_entry(chapter_code)
    idx = _ALL_CHAPTER_CODES.index(chapter_code)
    prev_code = _ALL_CHAPTER_CODES[idx - 1] if idx > 0 else None
    next_code = (
        _ALL_CHAPTER_CODES[idx + 1] if idx < len(_ALL_CHAPTER_CODES) - 1 else None
    )

    prev_chapter = _build_chapter_entry(prev_code) if prev_code else None
    next_chapter = _build_chapter_entry(next_code) if next_code else None

    sibling_chapters: list[dict[str, Any]] = []
    if chapter["isSpecial"]:
        for code in ("98", "99"):
            if code != chapter_code:
                sibling_chapters.append(_build_chapter_entry(code))
    else:
        for code, info in WCO_HS_2022_CHAPTERS.items():
            if info["section"] == chapter["sectionRoman"] and code != chapter_code:
                sibling_chapters.append(_build_chapter_entry(code))

    page_title = build_chapter_page_title(chapter_code, chapter["title"])
    meta_description = _build_chapter_meta_description(
        chapter_code=chapter_code,
        official_title=chapter["title"],
        section_roman=chapter["sectionRoman"],
        doc_ref=chapter["docRef"],
        is_reserved=chapter["isReserved"],
        is_special=chapter["isSpecial"],
        eudr_commodities=chapter["eudrCommodities"],
    )

    return {
        "chapter": chapter,
        "pageTitle": page_title,
        "metaDescription": meta_description,
        "prevChapter": prev_chapter,
        "nextChapter": next_chapter,
        "siblingChapters": sibling_chapters,
        "hierarchySteps": list(HIERARCHY_EXAMPLE_STEPS),
        "eudrApplicationDates": list(EUDR_APPLICATION_DATES),
        "eudrOverviewUrl": EUDR_OVERVIEW_URL,
        "wcoTocUrl": WCO_HS_2022_TOC_URL,
        "wcoOverviewUrl": WCO_HS_OVERVIEW_URL,
        "euCnUrl": EU_CN_OVERVIEW_URL,
        "ukTariffUrl": UK_TRADE_TARIFF_URL,
    }
