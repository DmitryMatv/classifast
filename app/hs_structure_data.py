"""Single source of truth for WCO HS 2022, EU CN, US HTS, UK, SG, and MY code structure data.

Sources verified against official documentation:
- WCO Harmonized System overview & 2022 Edition:
  https://www.wcoomd.org/en/topics/nomenclature/overview/what-is-the-harmonized-system.aspx
  https://www.wcoomd.org/en/topics/nomenclature/instrument-and-tools/hs-nomenclature-2022-edition/hs-nomenclature-2022-edition.aspx
- EU Combined Nomenclature (8-digit CN, Chapters 98 and 99 special coding system):
  https://taxation-customs.ec.europa.eu/customs/common-customs-tariff-cct/tariff-classification-goods/combined-nomenclature_en
- UK Integrated Online Tariff:
  https://www.trade-tariff.service.gov.uk/find_commodity
- EU Deforestation Regulation (EUDR) overview (7 commodity groups):
  https://environment.ec.europa.eu/topics/forests/eu-deforestation-regulation-eudr_en
"""

from __future__ import annotations

from typing import Any

WCO_HS_2022_SECTIONS: tuple[dict[str, Any], ...] = (
    {
        "roman": "I",
        "range": "01-05",
        "title": "Live animals; animal products",
    },
    {
        "roman": "II",
        "range": "06-14",
        "title": "Vegetable products",
    },
    {
        "roman": "III",
        "range": "15",
        "title": "Animal, vegetable or microbial fats and oils and their cleavage products; prepared edible fats; animal or vegetable waxes",
    },
    {
        "roman": "IV",
        "range": "16-24",
        "title": "Prepared foodstuffs; beverages, spirits and vinegar; tobacco and manufactured tobacco substitutes; products, whether or not containing nicotine, intended for inhalation without combustion; other nicotine containing products intended for the intake of nicotine into the human body",
    },
    {
        "roman": "V",
        "range": "25-27",
        "title": "Mineral products",
    },
    {
        "roman": "VI",
        "range": "28-38",
        "title": "Products of the chemical or allied industries",
    },
    {
        "roman": "VII",
        "range": "39-40",
        "title": "Plastics and articles thereof; rubber and articles thereof",
    },
    {
        "roman": "VIII",
        "range": "41-43",
        "title": "Raw hides and skins, leather, furskins and articles thereof; saddlery and harness; travel goods, handbags and similar containers; articles of animal gut (other than silk-worm gut)",
    },
    {
        "roman": "IX",
        "range": "44-46",
        "title": "Wood and articles of wood; wood charcoal; cork and articles of cork; manufactures of straw, of esparto or of other plaiting materials; basketware and wickerwork",
    },
    {
        "roman": "X",
        "range": "47-49",
        "title": "Pulp of wood or of other fibrous cellulosic material; recovered (waste and scrap) paper or paperboard; paper and paperboard and articles thereof",
    },
    {
        "roman": "XI",
        "range": "50-63",
        "title": "Textiles and textile articles",
    },
    {
        "roman": "XII",
        "range": "64-67",
        "title": "Footwear, headgear, umbrellas, sun umbrellas, walking-sticks, seat-sticks, whips, riding-crops and parts thereof; prepared feathers and articles made therewith; artificial flowers; articles of human hair",
    },
    {
        "roman": "XIII",
        "range": "68-70",
        "title": "Articles of stone, plaster, cement, asbestos, mica or similar materials; ceramic products; glass and glassware",
    },
    {
        "roman": "XIV",
        "range": "71",
        "title": "Natural or cultured pearls, precious or semi-precious stones, precious metals, metals clad with precious metal, and articles thereof; imitation jewellery; coin",
    },
    {
        "roman": "XV",
        "range": "72-83",
        "title": "Base metals and articles of base metal",
    },
    {
        "roman": "XVI",
        "range": "84-85",
        "title": "Machinery and mechanical appliances; electrical equipment; parts thereof; sound recorders and reproducers, television image and sound recorders and reproducers, and parts and accessories of such articles",
    },
    {
        "roman": "XVII",
        "range": "86-89",
        "title": "Vehicles, aircraft, vessels and associated transport equipment",
    },
    {
        "roman": "XVIII",
        "range": "90-92",
        "title": "Optical, photographic, cinematographic, measuring, checking, precision, medical or surgical instruments and apparatus; clocks and watches; musical instruments; parts and accessories thereof",
    },
    {
        "roman": "XIX",
        "range": "93",
        "title": "Arms and ammunition; parts and accessories thereof",
    },
    {
        "roman": "XX",
        "range": "94-96",
        "title": "Miscellaneous manufactured articles",
    },
    {
        "roman": "XXI",
        "range": "97",
        "title": "Works of art, collectors' pieces and antiques",
    },
)

WCO_HS_2022_CHAPTERS: dict[str, dict[str, Any]] = {
    "01": {"section": "I", "title": "Live animals"},
    "02": {"section": "I", "title": "Meat and edible meat offal"},
    "03": {
        "section": "I",
        "title": "Fish and crustaceans, molluscs and other aquatic invertebrates",
    },
    "04": {
        "section": "I",
        "title": "Dairy produce; birds' eggs; natural honey; edible products of animal origin, not elsewhere specified or included",
    },
    "05": {
        "section": "I",
        "title": "Products of animal origin, not elsewhere specified or included",
    },
    "06": {
        "section": "II",
        "title": "Live trees and other plants; bulbs, roots and the like; cut flowers and ornamental foliage",
    },
    "07": {"section": "II", "title": "Edible vegetables and certain roots and tubers"},
    "08": {
        "section": "II",
        "title": "Edible fruit and nuts; peel of citrus fruit or melons",
    },
    "09": {"section": "II", "title": "Coffee, tea, maté and spices"},
    "10": {"section": "II", "title": "Cereals"},
    "11": {
        "section": "II",
        "title": "Products of the milling industry; malt; starches; inulin; wheat gluten",
    },
    "12": {
        "section": "II",
        "title": "Oil seeds and oleaginous fruits; miscellaneous grains, seeds and fruit; industrial or medicinal plants; straw and fodder",
    },
    "13": {
        "section": "II",
        "title": "Lac; gums, resins and other vegetable saps and extracts",
    },
    "14": {
        "section": "II",
        "title": "Vegetable plaiting materials; vegetable products not elsewhere specified or included",
    },
    "15": {
        "section": "III",
        "title": "Animal, vegetable or microbial fats and oils and their cleavage products; prepared edible fats; animal or vegetable waxes",
    },
    "16": {
        "section": "IV",
        "title": "Preparations of meat, of fish, of crustaceans, molluscs or other aquatic invertebrates, or of insects",
    },
    "17": {"section": "IV", "title": "Sugars and sugar confectionery"},
    "18": {"section": "IV", "title": "Cocoa and cocoa preparations"},
    "19": {
        "section": "IV",
        "title": "Preparations of cereals, flour, starch or milk; pastrycooks' products",
    },
    "20": {
        "section": "IV",
        "title": "Preparations of vegetables, fruit, nuts or other parts of plants",
    },
    "21": {"section": "IV", "title": "Miscellaneous edible preparations"},
    "22": {"section": "IV", "title": "Beverages, spirits and vinegar"},
    "23": {
        "section": "IV",
        "title": "Residues and waste from the food industries; prepared animal fodder",
    },
    "24": {
        "section": "IV",
        "title": "Tobacco and manufactured tobacco substitutes; products, whether or not containing nicotine, intended for inhalation without combustion; other nicotine containing products intended for the intake of nicotine into the human body",
    },
    "25": {
        "section": "V",
        "title": "Salt; sulphur; earths and stone; plastering materials, lime and cement",
    },
    "26": {"section": "V", "title": "Ores, slag and ash"},
    "27": {
        "section": "V",
        "title": "Mineral fuels, mineral oils and products of their distillation; bituminous substances; mineral waxes",
    },
    "28": {
        "section": "VI",
        "title": "Inorganic chemicals; organic or inorganic compounds of precious metals, of rare-earth metals, of radioactive elements or of isotopes",
    },
    "29": {"section": "VI", "title": "Organic chemicals"},
    "30": {"section": "VI", "title": "Pharmaceutical products"},
    "31": {"section": "VI", "title": "Fertilisers"},
    "32": {
        "section": "VI",
        "title": "Tanning or dyeing extracts; tannins and their derivatives; dyes, pigments and other colouring matter; paints and varnishes; putty and other mastics; inks",
    },
    "33": {
        "section": "VI",
        "title": "Essential oils and resinoids; perfumery, cosmetic or toilet preparations",
    },
    "34": {
        "section": "VI",
        "title": 'Soap, organic surface-active agents, washing preparations, lubricating preparations, artificial waxes, prepared waxes, polishing or scouring preparations, candles and similar articles, modelling pastes, "dental waxes" and dental preparations with a basis of plaster',
    },
    "35": {
        "section": "VI",
        "title": "Albuminoidal substances; modified starches; glues; enzymes",
    },
    "36": {
        "section": "VI",
        "title": "Explosives; pyrotechnic products; matches; pyrophoric alloys; certain combustible preparations",
    },
    "37": {"section": "VI", "title": "Photographic or cinematographic goods"},
    "38": {"section": "VI", "title": "Miscellaneous chemical products"},
    "39": {"section": "VII", "title": "Plastics and articles thereof"},
    "40": {"section": "VII", "title": "Rubber and articles thereof"},
    "41": {
        "section": "VIII",
        "title": "Raw hides and skins (other than furskins) and leather",
    },
    "42": {
        "section": "VIII",
        "title": "Articles of leather; saddlery and harness; travel goods, handbags and similar containers; articles of animal gut (other than silk-worm gut)",
    },
    "43": {
        "section": "VIII",
        "title": "Furskins and artificial fur; manufactures thereof",
    },
    "44": {"section": "IX", "title": "Wood and articles of wood; wood charcoal"},
    "45": {"section": "IX", "title": "Cork and articles of cork"},
    "46": {
        "section": "IX",
        "title": "Manufactures of straw, of esparto or of other plaiting materials; basketware and wickerwork",
    },
    "47": {
        "section": "X",
        "title": "Pulp of wood or of other fibrous cellulosic material; recovered (waste and scrap) paper or paperboard",
    },
    "48": {
        "section": "X",
        "title": "Paper and paperboard; articles of paper pulp, of paper or of paperboard",
    },
    "49": {
        "section": "X",
        "title": "Printed books, newspapers, pictures and other products of the printing industry; manuscripts, typescripts and plans",
    },
    "50": {"section": "XI", "title": "Silk"},
    "51": {
        "section": "XI",
        "title": "Wool, fine or coarse animal hair; horsehair yarn and woven fabric",
    },
    "52": {"section": "XI", "title": "Cotton"},
    "53": {
        "section": "XI",
        "title": "Other vegetable textile fibres; paper yarn and woven fabrics of paper yarn",
    },
    "54": {
        "section": "XI",
        "title": "Man-made filaments; strip and the like of man-made textile materials",
    },
    "55": {"section": "XI", "title": "Man-made staple fibres"},
    "56": {
        "section": "XI",
        "title": "Wadding, felt and nonwovens; special yarns; twine, cordage, ropes and cables and articles thereof",
    },
    "57": {"section": "XI", "title": "Carpets and other textile floor coverings"},
    "58": {
        "section": "XI",
        "title": "Special woven fabrics; tufted textile fabrics; lace; tapestries; trimmings; embroidery",
    },
    "59": {
        "section": "XI",
        "title": "Impregnated, coated, covered or laminated textile fabrics; textile articles of a kind suitable for industrial use",
    },
    "60": {"section": "XI", "title": "Knitted or crocheted fabrics"},
    "61": {
        "section": "XI",
        "title": "Articles of apparel and clothing accessories, knitted or crocheted",
    },
    "62": {
        "section": "XI",
        "title": "Articles of apparel and clothing accessories, not knitted or crocheted",
    },
    "63": {
        "section": "XI",
        "title": "Other made up textile articles; sets; worn clothing and worn textile articles; rags",
    },
    "64": {
        "section": "XII",
        "title": "Footwear, gaiters and the like; parts of such articles",
    },
    "65": {"section": "XII", "title": "Headgear and parts thereof"},
    "66": {
        "section": "XII",
        "title": "Umbrellas, sun umbrellas, walking-sticks, seat-sticks, whips, riding-crops and parts thereof",
    },
    "67": {
        "section": "XII",
        "title": "Prepared feathers and down and articles made of feathers or of down; artificial flowers; articles of human hair",
    },
    "68": {
        "section": "XIII",
        "title": "Articles of stone, plaster, cement, asbestos, mica or similar materials",
    },
    "69": {"section": "XIII", "title": "Ceramic products"},
    "70": {"section": "XIII", "title": "Glass and glassware"},
    "71": {
        "section": "XIV",
        "title": "Natural or cultured pearls, precious or semi-precious stones, precious metals, metals clad with precious metal, and articles thereof; imitation jewellery; coin",
    },
    "72": {"section": "XV", "title": "Iron and steel"},
    "73": {"section": "XV", "title": "Articles of iron or steel"},
    "74": {"section": "XV", "title": "Copper and articles thereof"},
    "75": {"section": "XV", "title": "Nickel and articles thereof"},
    "76": {"section": "XV", "title": "Aluminium and articles thereof"},
    "77": {
        "section": "XV",
        "title": "Reserved for possible future use in the Harmonized System",
        "reserved": True,
    },
    "78": {"section": "XV", "title": "Lead and articles thereof"},
    "79": {"section": "XV", "title": "Zinc and articles thereof"},
    "80": {"section": "XV", "title": "Tin and articles thereof"},
    "81": {"section": "XV", "title": "Other base metals; cermets; articles thereof"},
    "82": {
        "section": "XV",
        "title": "Tools, implements, cutlery, spoons and forks, of base metal; parts thereof of base metal",
    },
    "83": {"section": "XV", "title": "Miscellaneous articles of base metal"},
    "84": {
        "section": "XVI",
        "title": "Nuclear reactors, boilers, machinery and mechanical appliances; parts thereof",
    },
    "85": {
        "section": "XVI",
        "title": "Electrical machinery and equipment and parts thereof; sound recorders and reproducers, television image and sound recorders and reproducers, and parts and accessories of such articles",
    },
    "86": {
        "section": "XVII",
        "title": "Railway or tramway locomotives, rolling-stock and parts thereof; railway or tramway track fixtures and fittings and parts thereof; mechanical (including electro-mechanical) traffic signalling equipment of all kinds",
    },
    "87": {
        "section": "XVII",
        "title": "Vehicles other than railway or tramway rolling-stock, and parts and accessories thereof",
    },
    "88": {"section": "XVII", "title": "Aircraft, spacecraft, and parts thereof"},
    "89": {"section": "XVII", "title": "Ships, boats and floating structures"},
    "90": {
        "section": "XVIII",
        "title": "Optical, photographic, cinematographic, measuring, checking, precision, medical or surgical instruments and apparatus; parts and accessories thereof",
    },
    "91": {"section": "XVIII", "title": "Clocks and watches and parts thereof"},
    "92": {
        "section": "XVIII",
        "title": "Musical instruments; parts and accessories of such articles",
    },
    "93": {
        "section": "XIX",
        "title": "Arms and ammunition; parts and accessories thereof",
    },
    "94": {
        "section": "XX",
        "title": "Furniture; bedding, mattresses, mattress supports, cushions and similar stuffed furnishings; luminaires and lighting fittings, not elsewhere specified or included; illuminated signs, illuminated name-plates and the like; prefabricated buildings",
    },
    "95": {
        "section": "XX",
        "title": "Toys, games and sports requisites; parts and accessories thereof",
    },
    "96": {"section": "XX", "title": "Miscellaneous manufactured articles"},
    "97": {
        "section": "XXI",
        "title": "Works of art, collectors' pieces and antiques",
    },
}

SPECIAL_CHAPTERS: dict[str, dict[str, str]] = {
    "98": {
        "title": "Special coding system (EU CN / national provisions)",
        "note": "Chapter 98 is outside standard WCO HS product chapters 01-97. In the EU Combined Nomenclature, Chapters 98 and 99 are used for a special coding system rather than regular goods subheadings.",
    },
    "99": {
        "title": "Special coding system (EU CN / national provisions)",
        "note": "Chapter 99 is outside standard WCO HS product chapters 01-97. In the EU Combined Nomenclature, Chapters 98 and 99 are used for a special coding system, and other customs authorities use Chapter 99 for temporary or national tariff provisions.",
    },
}

TARGET_SCHEDULES: tuple[dict[str, Any], ...] = (
    {
        "id": "auto",
        "label": "Auto-detect (4 / 6 / 8 / 10 digits)",
        "shortLabel": "Auto",
        "expectedLength": None,
        "scopeNote": "Checks digit-length structure (4, 6, 8, or 10 digits) and WCO HS 2022 chapter membership. Live duty rates, legal notes, and country-specific subheadings must be checked in the destination tariff.",
        "officialUrl": "https://www.wcoomd.org/en/topics/nomenclature/overview/what-is-the-harmonized-system.aspx",
        "officialLabel": "WCO Harmonized System overview",
        "classifastPath": "/HS/",
    },
    {
        "id": "hs6",
        "label": "Global HS6 (6 digits)",
        "shortLabel": "HS6",
        "expectedLength": 6,
        "scopeNote": "Checks WCO HS 2022 6-digit international subheading structure (Chapter 2, Heading 4, Subheading 6). Confirm exact subheading text in the WCO HS 2022 Nomenclature.",
        "officialUrl": "https://www.wcoomd.org/en/topics/nomenclature/instrument-and-tools/hs-nomenclature-2022-edition/hs-nomenclature-2022-edition.aspx",
        "officialLabel": "WCO HS Nomenclature 2022 Edition",
        "classifastPath": "/HS/",
    },
    {
        "id": "cn8",
        "label": "EU CN8 (8 digits)",
        "shortLabel": "EU CN8",
        "expectedLength": 8,
        "scopeNote": "Checks EU Combined Nomenclature 8-digit structure (HS6 base plus 2 CN digits). Chapters 98 and 99 belong to the EU CN special coding system. Confirm active CN lines, duty rates, and supplementary units in the EU Combined Nomenclature.",
        "officialUrl": "https://taxation-customs.ec.europa.eu/customs/common-customs-tariff-cct/tariff-classification-goods/combined-nomenclature_en",
        "officialLabel": "EU Combined Nomenclature",
        "classifastPath": "/CN/",
    },
    {
        "id": "hts10",
        "label": "US HTS10 (10 digits)",
        "shortLabel": "US HTS10",
        "expectedLength": 10,
        "scopeNote": "Checks US Harmonized Tariff Schedule 10-digit import structure (HS6, 8-digit rate line, 10-digit statistical suffix). Use Classifast's HTS lookup for 2026 HTS Rev. 11 lines and verify legal duty rates in the official US tariff schedule.",
        "officialUrl": "",
        "officialLabel": "",
        "classifastPath": "/HTS/",
    },
    {
        "id": "uk10",
        "label": "UK Trade Tariff (10 digits)",
        "shortLabel": "UK 10-digit",
        "expectedLength": 10,
        "scopeNote": "Checks 10-digit UK import commodity code structure (HS6 base plus 4 UK tariff digits). Verify live GB/NI descriptions, duty rates, and VAT on the UK Integrated Online Tariff.",
        "officialUrl": "https://www.trade-tariff.service.gov.uk/find_commodity",
        "officialLabel": "UK Integrated Online Tariff",
        "classifastPath": "/HS/",
    },
    {
        "id": "sg8",
        "label": "Singapore HS (8 digits)",
        "shortLabel": "Singapore 8-digit",
        "expectedLength": 8,
        "scopeNote": "Checks 8-digit Singapore HS structure (HS6 base plus 2 national digits). Competent Authority (CA) controls and duty rates must be verified externally on Singapore Customs.",
        "officialUrl": "",
        "officialLabel": "",
        "classifastPath": "/HS/",
    },
    {
        "id": "my8",
        "label": "Malaysia HS / AHTN (8 digits)",
        "shortLabel": "Malaysia 8-digit",
        "expectedLength": 8,
        "scopeNote": "Checks 8-digit Malaysia HS/AHTN structure (HS6 base plus 2 national digits). Import duty, SST, and permit rules must be verified externally on Royal Malaysian Customs.",
        "officialUrl": "",
        "officialLabel": "",
        "classifastPath": "/HS/",
    },
)

EUDR_OVERVIEW_URL = "https://environment.ec.europa.eu/topics/forests/eu-deforestation-regulation-eudr_en"

EUDR_COMMODITIES: tuple[dict[str, Any], ...] = (
    {
        "commodity": "Cattle",
        "chapters": ("01", "02", "41"),
        "hint": "Live cattle, beef, and cattle hides/leather.",
    },
    {
        "commodity": "Cocoa",
        "chapters": ("18",),
        "hint": "Cocoa beans, paste, butter, powder, chocolate, and cocoa preparations.",
    },
    {
        "commodity": "Coffee",
        "chapters": ("09",),
        "hint": "Coffee beans and roasted or decaffeinated coffee (check specific subheadings).",
    },
    {
        "commodity": "Oil palm",
        "chapters": ("15", "23", "29", "38"),
        "hint": "Palm oil, palm kernel products, and selected derived fatty acids/esters.",
    },
    {
        "commodity": "Rubber",
        "chapters": ("40",),
        "hint": "Natural rubber, tyres, and selected rubber articles.",
    },
    {
        "commodity": "Soya",
        "chapters": ("12", "15", "23"),
        "hint": "Soya beans, flour, oil, and oilcake.",
    },
    {
        "commodity": "Wood",
        "chapters": ("44", "47", "48", "49", "94"),
        "hint": "Timber, wood products, pulp, paper, printed matter, and wooden furniture.",
    },
)

EXAMPLE_CHIPS: tuple[dict[str, str], ...] = (
    {"label": "8517-13.00 00", "code": "8517-13.00 00", "schedule": "hts10"},
    {"label": "18061015", "code": "18061015", "schedule": "cn8"},
    {"label": "7701.10 (reserved)", "code": "7701.10", "schedule": "auto"},
    {"label": "8517.1 (odd length)", "code": "8517.1", "schedule": "auto"},
    {"label": "9901.00.00 (special)", "code": "9901.00.00", "schedule": "cn8"},
    {"label": "8517.13a (typo)", "code": "8517.13a", "schedule": "auto"},
)

DEFAULT_CODE = "1806.10.15"
DEFAULT_SCHEDULE = "cn8"


def get_hs_structure_payload() -> dict[str, Any]:
    """Return a JSON-serializable dict for the client-side checker and SSR template."""
    return {
        "defaultCode": DEFAULT_CODE,
        "defaultSchedule": DEFAULT_SCHEDULE,
        "sections": list(WCO_HS_2022_SECTIONS),
        "chapters": WCO_HS_2022_CHAPTERS,
        "specialChapters": SPECIAL_CHAPTERS,
        "schedules": list(TARGET_SCHEDULES),
        "eudrOverviewUrl": EUDR_OVERVIEW_URL,
        "eudrCommodities": list(EUDR_COMMODITIES),
        "exampleChips": list(EXAMPLE_CHIPS),
    }
