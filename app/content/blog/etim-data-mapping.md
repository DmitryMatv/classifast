---
slug: etim-data-mapping
title: ETIM Data Mapping: Map Products to ETIM 10.1 | Classifast
h1: ETIM Data Mapping: How to Map Product Data to ETIM 10.1
description: Step-by-step ETIM data mapping guide: clean technical specs, match products to ETIM 10.1 classes, export CSV/JSON, and convert BMEcat to ETIM xChange.
date: 2026-12-30
author: Dmitry Matv
---
ETIM data mapping matches raw technical product descriptions to standardized ETIM 10.1 product classes (EC codes), features, values, and units for PIM and B2B catalog exchange. Follow five steps: normalize descriptions, map ETIM 10.1 classes, resolve ambiguous specs, export or batch-tag via API, and convert BMEcat XML to ETIM xChange JSON.

## How the ETIM data model is structured

ETIM (ETIM Technical Information Model) is an open, supplier-independent, media-neutral classification standard with a flat class structure described in the [ETIM International classification documentation](https://www.etim-international.com/classification/). According to [ETIM International downloads](https://www.etim-international.com/downloads/), the model spans five technical sectors (electrotechnical, HVAC and plumbing, building materials, shipbuilding, and tools, hardware and site supplies), with 15 languages searchable in the official ETIM Classification Viewer.

Before building a data map from your ERP or PIM fields, know the six core elements defined across the official ETIM model and the [ETIM Classification Viewer](https://viewer.etim-international.com/):

| Model element | Role in ETIM | What you map from your catalog |
| --- | --- | --- |
| **Product classes (EC codes)** | Commercial product types for manufacturers, wholesalers, and webshops | Core product noun and technical function |
| **Modelling classes (MC codes)** | CAD and BIM geometry definitions with dimensional drawings, connection points, and linked product classes | Only used by designers and BIM/CAD software teams, not standard SKU catalogs |
| **Features** | Technical characteristics defined per class (for example, a lamp's socket, power, and light colour) | Specification attributes from datasheets and ERP attribute tables |
| **Values** | Predefined alphanumeric choices or numeric entries allowed for each feature | Normalized spec values matching the feature's allowed list or number type |
| **Units** | Standardized metric and imperial measurement units attached to numeric features | Measurement units (for example, A, V, W, mm, or kA) converted to the class unit |
| **Synonyms** | Alternative trade terms mapped to a class to aid search | Supplier or regional naming variants resolved to one official EC class |

Always assign the EC product class first. Every ETIM feature, allowed value list, and measurement unit belongs to a specific EC class, so attribute mapping cannot start until the product sits in the right class.

## Step 1: Prepare and normalize equipment descriptions

Raw ERP titles and supplier spreadsheets mix manufacturer part numbers, promotional wording, and pack counts into a single string. Before running lookups, separate the searchable technical identity from commercial metadata:

- **Keep:** core product noun, operating function, electrical or mechanical ratings (voltage, current, breaking capacity, poles, wattage, ingress protection), and mounting or form factor.
- **Strip or move to separate columns:** internal SKU codes, brand marketing adjectives, pallet or carton quantities, and pricing or availability notes.

Use the normalization pattern below when preparing your source table for ETIM class matching:

| Raw supplier or ERP string | Normalized technical description | What changed |
| --- | --- | --- |
| `ABB SH203-C20 MCB 6kA 20A 3P BOX/4` | `SH203-C20 Miniature Circuit Breaker 6kA 20A 3P` | Expanded `MCB` to full product noun and removed carton count `BOX/4` |
| `SUP-9912 NYY-J 3x2.5mm2 BLK DRUM 500M` | `Power cable NYY-J 3x2.5 mm2 underground copper black` | Stripped internal SKU and reel length; added core noun and application |
| `LUM-PRO E27 9W 4000K FROSTED 10PK` | `LED lamp E27 9W 4000K frosted` | Removed brand prefix and 10-pack count; kept base, wattage, and color temperature |
| `SW-2401 FLUSH 10A 250V WHITE NEW` | `Flush-mounted light switch 10A 250V white` | Replaced stock code and promo word `NEW` with mounting type and core noun |
| `PSU-DIN24 24VDC 5A 120W IND` | `DIN-rail DC power supply 24V 5A 120W` | Expanded `PSU` and `DIN` abbreviations into clear mounting and device terms |

## Step 2: Map product descriptions to ETIM 10.1 classes

You have two free ways to match normalized technical descriptions to ETIM product classes: manual lookup in the official viewer, or semantic lookup for faster matching when supplier wording differs from official ETIM titles.

### Option A: Manual baseline in the official ETIM Classification Viewer

For small batches or direct code checks, open the [ETIM Classification Viewer](https://viewer.etim-international.com/). It is free, requires no account, and supports 15 languages. Press `Ctrl+K` for quick search, stay under **Product classes · EC codes**, and search by product name, class code, or synonym (such as `luminaire` or `cable`).

### Option B: Semantic lookup in Classifast

When supplier descriptions use trade jargon, abbreviations, or mixed ratings that do not match official ETIM titles word for word, paste your normalized description into Classifast's free [ETIM Code Finder](/ETIM/) (no account required). It searches `ETIM version 10.1 (2025-12-03)` semantically and returns ranked EC classes with confidence scores in about a second.

You can switch between **Top 10**, **Top 30**, and **Top 100** results, toggle **Enhance query (beta)** when a raw listing needs extra context, copy any EC code with one click, and share direct lookup URLs with your catalog team.

![Classifast ETIM 10.1 semantic lookup results for circuit breaker showing the ETIM version 10.1 selector, query box, Top 10 and Enhance query (beta) controls, and ranked EC classes with confidence scores](/media/etim-data-mapping-c1d37f19/classifast-etim-10-1-semantic-lookup-results-for-03a64a4a.webp)

*Source: [Classifast ETIM 10.1 lookup for circuit breaker](https://classifast.com/ETIM/circuit_breaker/)*

Inspect these live ETIM 10.1 lookups to see how common technical descriptions resolve to ranked EC classes:

- [ETIM codes for circuit breaker](/ETIM/circuit_breaker/)
- [ETIM codes for cable](/ETIM/cable/)
- [ETIM codes for LED lamp](/ETIM/LED_lamp/)
- [ETIM codes for switch](/ETIM/switch/)
- [ETIM codes for power supply](/ETIM/power_supply/)

### Verify the matched class in the official ETIM Viewer

After finding a top EC candidate in Classifast, open its class link in the [ETIM Classification Viewer](https://viewer.etim-international.com/). Check that the class's predefined features, allowed values, and metric or imperial units actually match the specs on your product datasheet. If key ratings from your datasheet have no matching feature in that class, check the second or third ranked candidate instead.

## Step 3: Handle ambiguous technical specs and edge cases

Catalog mapping projects usually break on four recurring edge cases rather than on straightforward SKUs:

1. **Product classes (EC) vs. modelling classes (MC):** Always map sellable catalog items to **Product classes · EC codes**. **Modelling classes · MC codes** exist for CAD and BIM software to render dimensional drawings and connection points, not for wholesale product exchange.
2. **Assemblies vs. components, and accessories vs. main units:** A complete distribution board, a DIN-rail miniature circuit breaker, and a replacement auxiliary contact belong to different EC classes. State explicitly in your description whether the SKU is a complete unit, a spare part, or a mounting accessory.
3. **Multilingual supplier catalogs:** Suppliers often send German, French, Dutch, or Spanish datasheets for a single master catalog. Classifast accepts any input language and maps it to ETIM 10.1 classes, and the [ETIM Classification Viewer](https://viewer.etim-international.com/) lets you cross-check class and feature labels in 15 languages.
4. **ETIM version alignment across trading partners:** Classifast maps against `ETIM version 10.1 (2025-12-03)`, while downstream wholesalers or portals may still request ETIM 9.0 or 10.0, or adopt the ETIM 11.0 release published on [ETIM International downloads](https://www.etim-international.com/downloads/). When a trading partner requires a different release, download the official release package with change codes (available in IXF, CSV, and Excel) from ETIM International to trace renamed, split, or merged classes between versions.

### Pre-export ETIM mapping verification checklist

- Each SKU is assigned an EC product class, not an MC modelling class.
- For borderline matches, the top three ranked candidates were compared against the datasheet's technical features in the ETIM Viewer.
- Spare parts, kits, and accessories are separated from complete equipment classes.
- Numeric attributes use the metric or imperial units required by the trading partner's ETIM release.
- The ETIM release version (for example, ETIM 10.1) is recorded alongside the mapped codes.

## Step 4: Export ranked matches to CSV/JSON or automate bulk mapping

For single lookups or small review batches, use the built-in **CSV** and **JSON** export controls directly in Classifast's results view to download ranked EC codes, class names, confidence scores, and ETIM Viewer links for spreadsheet QA.

For supplier catalogs with hundreds or thousands of SKUs, automate batch tagging in Python using the [Classifast API on RapidAPI](https://rapidapi.com/DmitryMatv/api/classifast-api). The `GET /api/v1/rapid/classify` endpoint accepts `query`, `standard="ETIM"`, `top_k` (1 to 100, default 3), and an optional `version` parameter. Each JSON response returns `version` as a top-level field alongside a `results` array where each item contains `code`, `name`, `score`, and `url`.

```python
import csv
import requests

RAPIDAPI_HOST = "<rapidapi-host-from-classifast-api-listing>"
RAPIDAPI_KEY = "<your-rapidapi-key>"
REVIEW_THRESHOLD = 0.80

catalog_rows = [
    {"sku": "SKU-1001", "description": "SH203-C20 Miniature Circuit Breaker 6kA 20A 3P"},
    {"sku": "SKU-1002", "description": "LED lamp E27 9W 4000K frosted"},
    {"sku": "SKU-1003", "description": "DIN-rail DC power supply 24V 5A 120W"},
]

with open("etim_mapping_review.csv", "w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(
        handle,
        fieldnames=[
            "sku",
            "description",
            "etim_version",
            "top_code",
            "top_name",
            "top_score",
            "top_url",
            "alt_codes",
            "needs_review",
        ],
    )
    writer.writeheader()

    for row in catalog_rows:
        response = requests.get(
            f"https://{RAPIDAPI_HOST}/api/v1/rapid/classify",
            headers={
                "x-rapidapi-host": RAPIDAPI_HOST,
                "x-rapidapi-key": RAPIDAPI_KEY,
            },
            params={
                "query": row["description"],
                "standard": "ETIM",
                "top_k": 3,
            },
            timeout=20,
        )
        response.raise_for_status()
        payload = response.json()
        matches = payload["results"]
        top = matches[0]
        alt_codes = "; ".join(f"{m['code']} ({round(m['score'], 3)})" for m in matches[1:])

        writer.writerow(
            {
                "sku": row["sku"],
                "description": row["description"],
                "etim_version": payload["version"],
                "top_code": top["code"],
                "top_name": top["name"],
                "top_score": round(top["score"], 4),
                "top_url": top.get("url") or "",
                "alt_codes": alt_codes,
                "needs_review": top["score"] < REVIEW_THRESHOLD,
            }
        )
```

Call `GET /api/v1/rapid/standards` on the same RapidAPI listing to inspect every active standard and edition name before running a scheduled ETL job. Flagging rows below your confidence threshold lets catalog specialists review only ambiguous items while keeping the top three candidates visible in the spreadsheet.

## Step 5: Convert BMEcat XML catalogs to ETIM xChange JSON for EDI

EDI mapping in ETIM supply chains often requires converting BMEcat XML product catalogs into the JSON-based [ETIM xChange V2.0](https://www.etim-international.com/downloads/etim-xchange_v2-0-2025-11-27-zip/) format.

To convert a BMEcat XML file to ETIM xChange JSON with Classifast's companion [BMEcat to ETIM xChange Converter 1.0](https://converter.classifast.com/):

1. **Upload your BMEcat XML catalog:** Open the converter and drag your XML file onto **Drop your file here or Upload** (or click **Upload** to select it).
2. **Run the conversion:** The converter maps xChange fields to ETIM BMEcat fields where possible, strictly in accordance with the official ETIM mapping documentation.
3. **Know how your catalog file is handled:** Uploaded files are not stored. Your XML file is permanently deleted from the server immediately after processing, whether the conversion succeeds or fails.
4. **Validate before EDI delivery:** Spot-check the output JSON for intact ETIM EC class codes, feature values, and units before sending the file to a wholesaler or importing it into a PIM.

## ETIM vs. UNSPSC and HTS in B2B catalogs

Many industrial manufacturers and distributors carry three classification codes per SKU because each standard solves a different business job:

| Standard | Primary use in B2B operations | Structure | Related Classifast guide |
| --- | --- | --- | --- |
| **ETIM 10.1** | Technical product attributes, faceted webshop filters, PIM, and wholesale EDI | Flat EC product classes with class-specific features, values, and units | [ETIM Code Finder](/ETIM/) |
| **UNSPSC** | Procurement spend analytics, ERP purchasing categories, and e-procurement portals | 4-tier, 8-digit hierarchy (Segment, Family, Class, Commodity) | [UNSPSC Taxonomy Guide](/blog/unspsc-taxonomy/) |
| **HTS** | U.S. import customs declarations, duty calculation, and trade compliance | 10-digit tariff schedule extending the 6-digit global HS | [How to Determine Your 10-Digit US HTS Code](/blog/how-to-determine-hts-code/) |

If your catalog needs all three standards across the same product master, you can search ETIM, UNSPSC, HTS, and 11 other classification systems from the [Classifast homepage](/).

## FAQ

### Which ETIM version does Classifast map against?

Classifast's [ETIM Code Finder](/ETIM/) maps technical product descriptions against `ETIM version 10.1 (2025-12-03)`. When calling the RapidAPI `GET /api/v1/rapid/classify` endpoint, the exact active edition is returned in the top-level `version` field of every JSON response. If a trading partner requires ETIM 9.0, 10.0, or 11.0, cross-check class changes using the official change-code release files on [ETIM International downloads](https://www.etim-international.com/downloads/).

### Can you map non-English technical product descriptions to ETIM 10.1?

Yes. Classifast accepts product descriptions in any language and returns ranked ETIM 10.1 EC classes with confidence scores. After matching the EC class, you can switch among 15 languages inside the official [ETIM Classification Viewer](https://viewer.etim-international.com/) to verify localized class and feature labels.

### Do you still need ETIM features after mapping an ETIM class?

Yes. Assigning the EC product class is the required first step, because ETIM defines its technical features, allowed values, and metric or imperial units per class. Once the EC class is verified, populate its features in your PIM or BMEcat/ETIM xChange export so buyers and webshops can filter and compare products accurately.
