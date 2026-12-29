---
slug: how-to-determine-hts-code
title: How to Determine Your HTS Code: 10-Digit Guide | Classifast
h1: How to Determine Your 10-Digit US HTS Code
description: Step-by-step guide to determining your 10-digit US HTS code: product specs, WCO GRI rules, HS-to-HTS lookup, 2026 schedule checks, and binding rulings.
date: 2026-12-29
author: Dmitry Matv
---
To determine your 10-digit US HTS code, document material, processing state, and function, find the 6-digit HS subheading using the General Rules of Interpretation, expand to the 10-digit US tariff line, and check exclusions. Confirm ambiguous imports with a CBP binding ruling. Start with Classifast's free [HTS Code Finder](/HTS/).

## How a 10-digit US HTS code is structured

According to [Trade.gov's guide to Harmonized System (HS) codes](https://www.trade.gov/harmonized-system-hs-codes), the World Customs Organization (WCO) maintains the 6-digit HS as the global foundation for classifying traded physical goods and updates it every five years. Expanding from that 6-digit level, the United States requires a 10-digit code: the Harmonized Tariff Schedule (HTS), administered by the U.S. International Trade Commission (USITC), for imports, and Schedule B, administered by the U.S. Census Bureau, for exports. The first six digits always match for the same physical product, even though digits 7 through 10 can differ between HTS and Schedule B.

| Segment | Digits | Format | Role in classification | Governing layer |
| --- | --- | --- | --- | --- |
| **Chapter** | 2 | `XX` | Broad product group (for example, textiles, machinery, or footwear) | WCO HS |
| **Heading** | 4 | `XXXX` | Specific commodity category within the chapter | WCO HS |
| **HS Subheading** | 6 | `XXXX.XX` | Internationally standardized product definition shared by trading partners | WCO HS |
| **US Tariff Rate Line** | 8 | `XXXX.XX.XX` | Legal US subdivision used to determine import duty treatment | USITC (HTS) |
| **Statistical Suffix** | 10 | `XXXX.XX.XX.XX` | Full US import reporting line for customs declarations and trade statistics | USITC (HTS) |

Because the first six digits carry over across borders, knowing how to get an HS tariff code gives you the exact starting point for finding the 10-digit US HTS line. If you also ship goods to the European Union, the same 6-digit HS base extends into the 8-digit Combined Nomenclature, searchable in Classifast's [CN Code Finder](/CN/).

## Step 1: Gather the product specs customs classifies by

Tariff classification depends on what the product is physically as imported, not on its brand name, SKU, or marketing label. Write a customs-grade description before searching any schedule. Copy and fill out the template below for each product:

```text
Product type (core noun):
Primary material composition (by weight or %):
Processing state (raw, fresh, frozen, roasted, knitted, assembled, etc.):
Intended function or end use:
Key technical specs (power source, dimensions, capacity, or voltage):
Packaging or retail status (bulk, set, or packed for retail sale):
```

Vague commercial invoice lines omit the traits that separate one tariff line from another. Comparing raw supplier text with a customs-grade description shows what needs to be added before you search:

| Raw invoice line (avoid) | Why it fails | Customs-grade description (use this) |
| --- | --- | --- |
| `Widget Pro X500` | Brand and model name omit material, processing state, and function | Specify the core item noun, primary material, whether it is assembled, and what job it performs |
| `Phone` | Missing device type or technology | `Smartphone` (clean core noun describing a cellular handset) |
| `Cotton t-shirt` | Missing garment cut, sleeve length, and fabric construction | `Women's 100% cotton knitted t-shirt, dyed, short sleeves` |
| `Coffee beans` | Missing processing state and packaging | `Roasted decaffeinated Arabica coffee beans in 1kg retail bags` |

Once your description is specific, paste it into Classifast's free [HTS Code Finder](/HTS/) (no account required). It searches the `2026 HTS Revision 11 (July 1, 2026)` schedule semantically and returns ranked 10-digit candidate lines with confidence scores in about a second, with optional exact lookup for codes you already hold. See how common import descriptions resolve in these live examples:

- [HTS codes for smartphone](/HTS/smartphone/)
- [HTS codes for cotton apparel](/HTS/cotton_apparel/)
- [HTS codes for coffee beans](/HTS/coffee_beans/)
- [HTS codes for auto parts](/HTS/auto_parts/)
- [HTS codes for steel products](/HTS/steel_products/)
- [HTS codes for hydraulic tools](/HTS/hydraulic_tools/)

## Step 2: Match the 6-digit HS subheading using the WCO GRI rules

If you need to know how to get a HS tariff code from scratch, start with the 6-digit subheading under the [World Customs Organization Harmonized System](https://www.wcoomd.org/en/topics/nomenclature/overview/what-is-the-harmonized-system.aspx). Customs authorities worldwide apply the six General Rules of Interpretation (GRI 1 through 6) in strict numerical order: you only move to the next rule when the previous rule cannot resolve the classification.

| Rule | What it means in plain English | When to use it |
| --- | --- | --- |
| **GRI 1** | Classify by the exact terms of the headings and any relevant Section or Chapter notes | First step for every product; resolves most straightforward goods |
| **GRI 2** | Covers incomplete or unfinished articles that already have the essential character of the finished good, plus unassembled goods, mixtures, and combinations | Knock-down kits, partially assembled parts, or mixed materials |
| **GRI 3** | Breaks ties when two or more headings seem to apply: prefer the most specific description (3a), then essential character for composite goods/sets (3b), then the heading last in numerical order (3c) | Multi-function gadgets, bundled retail sets, or blended items |
| **GRI 4** | Assign goods that cannot be classified under GRI 1-3 to the heading for the goods they are most akin to | Novel or unusual items with no clear heading |
| **GRI 5** | Classifies specially shaped cases/containers with the product they hold, and normal packing materials with the goods | Instrument cases, jewelry boxes, and standard retail packaging |
| **GRI 6** | Applies GRI 1-5 again at the subheading level, comparing only subheadings at the same indentation level | Narrowing a 4-digit heading down to the correct 6-digit HS subheading |

To test a plain-English description against the 6-digit international nomenclature directly, run it through Classifast's free [HS Code Finder](/HS/) (HS6 2022). Once you identify the best 6-digit HS subheading, you are ready to expand it to 10 digits for US imports.

## Step 3: Expand from 6-digit HS to the 10-digit US HTS line

With your 6-digit HS subheading confirmed (or starting directly from your product description in Classifast's [HTS Code Finder](/HTS/)), narrow down to the full 10-digit US line in the `2026 HTS Revision 11 (July 1, 2026)` schedule administered by the USITC.

1. **Read the full path from heading down to the 10-digit line.** Every indented line inherits the conditions of its parent lines. Never match a short line title in isolation without reading its parent descriptions.
2. **Check Section and Chapter notes for exclusions.** Material and function exclusions can move an item into an entirely different chapter. For example, a kitchen knife with a ceramic blade is excluded from metal cutlery headings and classified with ceramic products instead.
3. **Avoid generic "Other" lines prematurely.** In the US HTS, a line labeled `Other` covers only goods not named by its sibling lines. Read every named sibling line first to verify your product does not fit a more specific description.
4. **Confirm against the official USITC schedule.** Use Classifast to jump straight to strong 10-digit candidates, then verify the legal wording, notes, and footnotes of your selected line in the official USITC Harmonized Tariff Schedule.

### Worked walkthrough: from invoice line to verified 10-digit candidate

Suppose a supplier invoice lists only `Coffee beans`. That line cannot be classified reliably because customs distinguishes roasted from unroasted beans and decaffeinated from caffeinated coffee.

1. **Rewrite using the Step 1 template:** `Roasted decaffeinated Arabica coffee beans in 1kg retail bags`. Now processing state (roasted, decaffeinated) and retail packaging are clear.
2. **Run a lookup:** Check candidates in Classifast's [HTS codes for coffee beans](/HTS/coffee_beans/) or paste the full description into [HTS Code Finder](/HTS/) to rank matching `2026 HTS Revision 11` lines by relevance.
3. **Read the hierarchy and notes:** Confirm the parent heading covers coffee, verify sibling lines for decaffeinated versus not decaffeinated and roasted versus unroasted, and double-check that the product is not mixed with coffee substitutes.
4. **Record the full 10-digit line and edition:** Save the verified 10-digit HTS number together with the schedule version (`2026 HTS Revision 11`) and the written product specification so your broker and future shipments stay consistent.

### Repeatable HTS verification checklist

- Product description states core noun, material, processing state, function, and packaging (no brand-only labels).
- First 6 digits match the intended WCO HS subheading under GRI 1-6.
- Relevant Section and Chapter notes and exclusions have been checked.
- Every specific sibling line was ruled out before selecting any `Other` line.
- Final 10-digit line and schedule revision match the official USITC HTS.

## Step 4: Verify import compliance and duty considerations

Once you have a candidate 10-digit US HTS line, review what that code governs for your shipment. Accurate [HS-based classification](https://www.trade.gov/harmonized-system-hs-codes) is used to:

- Determine applicable import tariff (duty) rates and check whether a product qualifies for a preferential tariff under a free trade agreement.
- Complete required shipping documentation, including commercial invoices, shipper's letters of instructions, and certificates of origin.
- Report US export shipments in the Automated Export System (AES) when the value is more than $2,500 or the item requires a license (using the 10-digit Schedule B number for exports).
- Conduct market research, gather trade statistics, and comply with applicable U.S. laws.

Because the importer of record is legally responsible for using the right classification even when a supplier supplies a code, always verify the official USITC schedule entry for current duty rates, special program indicators, and any additional trade measures before clearing goods.

## Step 5: Request a CBP binding advance ruling for ambiguous products

When two headings remain plausible after applying GRI 1-6, or when a product is a composite item, novel assembly, or high-value recurring import, do not guess. Consult a licensed customs broker, and when legal certainty is required, request a binding advance ruling from U.S. Customs and Border Protection.

[CBP binding advance rulings](https://www.cbp.gov/trade/rulings) and other legal decisions establish how CBP will treat a prospective import transaction, including its tariff classification and appraised value, before shipments arrive at the port.

## Common HTS classification mistakes to avoid

- **Searching by brand or model name only:** Entries like `Widget Pro X500` hide the material, processing state, and function customs actually classifies by.
- **Picking an `Other` line too early:** Always read sibling lines at the same indentation level; `Other` applies only when no named sibling fits.
- **Confusing US import HTS with export Schedule B:** Both are 10 digits and share the first 6 HS digits, but digits 7 through 10 can differ between import HTS and export Schedule B.
- **Skipping Chapter notes and composite-good rules:** Exclusions can move a product to a completely different chapter, and bundled sets or multi-material items require GRI 2 and GRI 3 analysis.
- **Trusting supplier-provided codes unverified:** Suppliers often ship under older HS editions or another country's domestic extensions. Always confirm against the current US schedule (`2026 HTS Revision 11`).

If you also manage internal ERP, spend analytics, or business-level codes alongside customs tariffs, see Classifast's [UNSPSC Taxonomy Guide](/blog/unspsc-taxonomy/), [How Do I Find My NAICS Code?](/blog/how-to-find-your-naics-code/), and the [Classifast blog](/blog/).

## Bulk HTS lookup via RapidAPI

When classifying a multi-SKU import catalog instead of a single product, you can call the [Classifast API on RapidAPI](https://rapidapi.com/DmitryMatv/api/classifast-api) with `"standard": "HTS"`:

```python
import requests

RAPIDAPI_HOST = "<rapidapi-host-from-classifast-api-listing>"
RAPIDAPI_KEY = "<your-rapidapi-key>"

products = [
    "Women's 100% cotton knitted t-shirt, dyed, short sleeves",
    "Roasted decaffeinated Arabica coffee beans in 1kg retail bags",
    "Smartphone",
]

for description in products:
    response = requests.get(
        f"https://{RAPIDAPI_HOST}/classify",
        headers={
            "x-rapidapi-host": RAPIDAPI_HOST,
            "x-rapidapi-key": RAPIDAPI_KEY,
        },
        params={
            "query": description,
            "standard": "HTS",
            "top_k": 3,
        },
        timeout=20,
    )
    response.raise_for_status()
    payload = response.json()
    top = payload["results"][0]
    print(
        f"{description} -> {top['code']} {top['name']} "
        f"(score={round(top['score'], 3)}, version={payload['version']})"
    )
```

Each JSON response includes `query`, `standard`, `version`, `processing_time`, and a `results` array containing `code`, `name`, `score` (0 to 1), and a reference `url`. Call `GET /standards` to check active editions supported by [Classifast](https://classifast.com/).

## FAQ

### How is an HTS code determined?

A 10-digit US HTS code is determined by documenting the imported product's material composition, processing state, function, and packaging, applying the WCO General Rules of Interpretation (GRI 1-6) in order to find the 6-digit HS subheading, and then narrowing to the matching 10-digit US tariff line while checking Section and Chapter exclusions. Ambiguous or high-risk products can be confirmed with a binding advance ruling from [CBP](https://www.cbp.gov/trade/rulings).

### How do I find the HS code for my product?

Start with a plain-English description focused on what the item physically is (core noun, material, processing state, and use) rather than its brand name. Enter that description into Classifast's free [HS Code Finder](/HS/) to get ranked 6-digit HS6 2022 subheadings, then verify the heading and subheading notes under the WCO rules.

### How do I convert an HS code to an HTS code?

Take the 6-digit HS subheading as your prefix, because the first six digits of a US HTS code match the international HS subheading for the same product. Next, check the US-specific 8-digit tariff rate lines and 10-digit statistical suffixes under that 6-digit prefix in the current USITC schedule (or run your detailed product description in Classifast's [HTS Code Finder](/HTS/) for `2026 HTS Revision 11` matches) to select the exact 10-digit line.

### Do US exporters use an HTS code or a Schedule B number?

US importers use the 10-digit Harmonized Tariff Schedule (HTS), administered by the USITC, while US exporters use the 10-digit Schedule B number, administered by the U.S. Census Bureau, according to [Trade.gov](https://www.trade.gov/harmonized-system-hs-codes). Although both share the same first six HS digits, their final four digits can differ, so verify the Schedule B number for exports reported in AES.
