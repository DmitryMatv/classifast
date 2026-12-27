---
slug: unspsc-taxonomy
title: UNSPSC Taxonomy Guide: 4-Tier Code Structure | Classifast
h1: UNSPSC Taxonomy Guide
description: Learn the 4-tier 8-digit UNSPSC taxonomy structure, verify UNv260801 codes, tag catalogs via RapidAPI, and map UNSPSC to CPV, NAICS, and HTS.
date: 2026-12-27
author: Dmitry Matv
---
The UNSPSC taxonomy (United Nations Standard Products and Services Code), provided by the United Nations Development Programme, is a four-level, eight-digit hierarchical classification system for products and services used in procurement, spend analytics, and catalog management. Each two-digit pair narrows a purchase from a broad sector down to a specific item or service.

| Level | Digit mask | Role in hierarchy | Example 1 (Software) | Example 2 (Office supplies) |
| --- | --- | --- | --- | --- |
| **Segment** | `XX000000` | Broadest industry or product grouping | `43000000` Information Technology Broadcasting and Telecommunications | `44000000` Office Equipment & Accessories |
| **Family** | `XXYY0000` | Related category within the segment | `43230000` Software | `44120000` Office supplies |
| **Class** | `XXYYZZ00` | Group of items sharing common use or function | `43232100` Content authoring and editing software | `44121700` Writing instruments |
| **Commodity** | `XXYYZZKK` | Specific substitutable product or service | `43232104` Word processing software | `44121706` Wooden pencils |

## How the 8-digit UNSPSC code structure works

Every UNSPSC code contains eight digits divided into four consecutive two-digit pairs: Segment (`XX`), Family (`YY`), Class (`ZZ`), and Commodity (`KK`). Higher tiers pad unused trailing positions with zeros so every level retains an eight-digit integer format.

In the [O*NET 28.3 UNSPSC Reference](https://www.onetcenter.org/dictionary/28.3/excel/unspsc_reference.html), `43232104` (Word processing software) rolls up through Class `43232100` (Content authoring and editing software), Family `43230000` (Software), and Segment `43000000` (Information Technology Broadcasting and Telecommunications). The same structure applies to industrial materials: `12131704` (Explosive initiators) sits inside Class `12131700` (Igniters), Family `12130000` (Explosive materials), and Segment `12000000` (Chemicals including Bio Chemicals and Gas Materials).

Because each level embeds its parent digits, procurement and ERP systems can aggregate line-item spend automatically. Tagging a laptop purchase as `43211503` (Notebook computers), alongside neighboring commodities `43211508` (Personal computers) and `43211507` (Desktop computers), lets analysts report at the Commodity level for vendor comparison or roll spend up to the 6-digit Class (`43211500`), 4-digit Family (`43210000`), or 2-digit Segment (`43000000`) without re-coding invoices. Always assign an 8-digit Commodity code (ending in non-zero digits) for purchase orders and product catalogs unless a reporting template specifically requests a Segment or Family summary.

## Major UNSPSC functional groups and versions

At the highest organizational view, the [United Nations Global Marketplace (UNGM) UNSPSC directory](https://www.ungm.org/Public/UNSPSC) groups all UNSPSC segments into 10 top-level functional groups covering raw materials, industrial goods, consumer items, and services:

| Group | UNGM functional group title |
| --- | --- |
| **A** | Raw Materials, Chemicals, Paper, Fuel |
| **B** | Industrial Equipment & Tools |
| **C** | Components & Supplies |
| **D** | Construction, Transportation & Facility Equipment & Supplies |
| **E** | Medical, Laboratory & Test Equipment & Supplies & Pharmaceuticals |
| **F** | Food, Cleaning & Service Industry Equipment & Supplies |
| **G** | Business, Communication & Technology Equipment & Supplies |
| **H** | Defense, Security & Safety Equipment & Supplies |
| **I** | Personal, Domestic & Consumer Equipment & Supplies |
| **J** | Services |

Version alignment matters when exchanging catalogs between buyers, suppliers, and ERP systems. New commodities are added and titles are refined across UNSPSC releases, so two systems running different editions may not share every code. For example, the [O*NET 28.3 UNSPSC Reference](https://www.onetcenter.org/dictionary/28.3/excel/unspsc_reference.html) maps tools and technologies against UNSPSC version `23.0701`, while Classifast's [UNSPSC Code Finder](/UNSPSC/) searches edition `UNv260801`. Check which UNSPSC edition your procurement portal or ERP master expects before importing a supplier file.

## How to find and verify an 8-digit UNSPSC code

Manual spreadsheet searches fail when supplier product titles use brand names or trade jargon that differs from official UNSPSC wording. Follow these four steps to find and verify an 8-digit commodity code.

### 1. Strip brand names and focus on the core noun and function

Write a concise description centered on what the item or service is and how it is used. For example, "Apple MacBook Air (13-inch, M3, 2024)" maps to `43211503` (Notebook computers) because the core product is a notebook computer, not a brand or screen dimension. Include material or power type only when it changes the product category (such as cordless drill versus manual hand drill).

### 2. Search in plain English with semantic lookup

Paste your product or service description into Classifast's free [UNSPSC Code Finder](/UNSPSC/) (no account required) to get ranked 8-digit `UNv260801` matches with confidence scores in about a second. Inspect these live lookups to see how common procurement descriptions resolve to UNSPSC commodities:

- [UNSPSC codes for hand tools](/UNSPSC/hand_tools/)
- [UNSPSC codes for fasteners](/UNSPSC/fasteners/)
- [UNSPSC codes for projector](/UNSPSC/projector/)
- [UNSPSC codes for power drill](/UNSPSC/power_drill/)

### 3. Verify existing 8-digit codes by exact ID and parent hierarchy

When auditing a supplier spreadsheet or checking a code printed on a quote, enter the 8-digit code directly into the [UNSPSC Code Finder](/UNSPSC/) to confirm its current title. You can also browse the parent Class and Family or download reference lists via the Export to Excel tool in the [UNGM UNSPSC directory](https://www.ungm.org/Public/UNSPSC). Confirm two details during verification: the code belongs to the right parent Class, and its final two digits are non-zero if your system requires Commodity-level precision.

### 4. Confirm edition compatibility before ERP or PIM import

Record the UNSPSC edition alongside every catalog export (`UNv260801` in Classifast). If a customer portal rejects a valid `UNv260801` code, check whether that portal runs an older UNSPSC release and map the item to the nearest active Commodity or Class in their required edition.

## UNSPSC vs. HTS, HS, NAICS, and CPV

UNSPSC is not the same as an HTS, HS, NAICS, or CPV code. Each standard classifies a different object (purchased catalog items, traded physical goods at customs, business establishments, or EU public tenders) and is maintained by a different authority.

| Standard | Code format | What it classifies | Governing authority | Free lookup |
| --- | --- | --- | --- | --- |
| **UNSPSC** | 8 digits (4 levels: Segment, Family, Class, Commodity) | Purchased goods and services for procurement, spend analytics, and catalogs | United Nations Development Programme (UNDP) | [UNSPSC Code Finder](/UNSPSC/) |
| **HS / HTS** | 6-digit global HS; 10-digit U.S. HTS | Physical goods crossing customs borders for tariffs and trade statistics | [World Customs Organization (WCO)](https://www.wcoomd.org/en/topics/nomenclature/overview/what-is-the-harmonized-system.aspx) (HS); U.S. tariff schedule (HTS) | [HS](/HS/) and [HTS](/HTS/) (e.g., [HTS codes for laptops](/HTS/laptops/)) |
| **NAICS** | 6 digits (2-digit sector to 6-digit national industry) | Business establishments by primary revenue-generating activity | U.S. OMB, Statistics Canada, and INEGI | [NAICS Code Finder](/NAICS/) |
| **CPV 2008** | 8 digits plus 9th verification digit (`XXXXXXXX-Y`) and supplementary vocabulary | Public procurement contracts (supplies, works, services) in the EU | European Union under Regulation (EC) No. 213/2008 ([EU TED](https://ted.europa.eu/en/simap/cpv)) | [CPV Classifier](/CPV/) (e.g., [CPV codes for managed IT services](/CPV/managed_IT_services/)) |

- **UNSPSC vs. HTS and HS:** Customs nomenclatures built on the Harmonized System classify physical goods by material composition, processing state, and physical function to calculate import duties. Services such as cloud hosting or equipment maintenance have UNSPSC codes but no HS or HTS tariff codes.
- **UNSPSC vs. NAICS:** NAICS classifies the company itself, whereas UNSPSC classifies the products and services that company buys or sells. A single manufacturing company carries one primary 6-digit NAICS code while purchasing across hundreds of 8-digit UNSPSC commodities. For company-level business codes, see [Industry Codes Guide](/blog/industry-codes/) and [How Do I Find My NAICS Code?](/blog/how-to-find-your-naics-code/).
- **UNSPSC vs. CPV 2008:** According to [EU TED](https://ted.europa.eu/en/simap/cpv), the Common Procurement Vocabulary has been mandatory for EU public procurement notices since 1 February 2006. The current CPV 2008 edition (adopted by Regulation (EC) No. 213/2008 and in use since 17 September 2008) uses an 8-digit tree structure (divisions, groups, classes, and categories) plus a 9th check digit, alongside an optional alphanumeric supplementary vocabulary for qualitative details.

## Mapping UNSPSC to CPV for cross-border procurement

Organizations operating across North America and the European Union frequently maintain ERP spend cubes and supplier catalogs in UNSPSC while publishing or bidding on public tenders in CPV 2008. Because UNSPSC and CPV hierarchies split categories differently at lower levels, teams often align reporting systems using a Level 1+2 (Segment and Family) crosswalk.

The table below shows five real Level 1+2 rows from Classifast's `UNSPSC UNv260801.1 -> CPV 2008` crosswalk sample, illustrating how UNSPSC Family codes align to primary CPV 2008 matches:

| UNSPSC code | Level | UNSPSC title | Primary CPV match | CPV title |
| --- | --- | --- | --- | --- |
| `10100000` | Family | Live animals | `03320000-8` | Cattle, livestock and small animals |
| `10120000` | Family | Animal feed | `15710000-8` | Prepared animal feeds for farm and other animals |
| `10150000` | Family | Seeds and bulbs and seedlings and cuttings | `03121100-6` | Live plants, bulbs, roots, cuttings and slips |
| `10170000` | Family | Fertilizers and plant nutrients and herbicides | `24430000-7` | Animal or vegetal fertilisers |
| `10190000` | Family | Pest control products | `33691300-3` | Ectoparasiticides, incl. scabicides, insecticides and repellents |

To download a CSV sample or use a complete 617-category Level 1+2 reference table, visit [UNSPSC to CPV Mapping](/mapping/unspsc-to-cpv-mapping/). If your team exports CPV-coded EU tender data and needs to normalize it into an internal UNSPSC hierarchy, use [CPV to UNSPSC Mapping](/mapping/cpv-to-unspsc-mapping/).

## Bulk UNSPSC catalog tagging via RapidAPI

When classifying thousands of SKUs, supplier catalog rows, or purchase order lines, you can call the [Classifast API on RapidAPI](https://rapidapi.com/DmitryMatv/api/classifast-api) directly from Python or an ETL pipeline. The `GET /classify` endpoint accepts `query`, `standard` (`UNSPSC`), `top_k` (1 to 100, default 3), and an optional `version` string.

```python
import requests

RAPIDAPI_HOST = "<rapidapi-host-from-classifast-api-listing>"
RAPIDAPI_KEY = "<your-rapidapi-key>"

catalog_items = [
    "Stainless steel hex bolts M8 x 40mm",
    "Commercial monochrome laser multifunction printer",
    "Annual cloud backup software subscription",
]

for description in catalog_items:
    response = requests.get(
        f"https://{RAPIDAPI_HOST}/classify",
        headers={
            "x-rapidapi-host": RAPIDAPI_HOST,
            "x-rapidapi-key": RAPIDAPI_KEY,
        },
        params={
            "query": description,
            "standard": "UNSPSC",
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

Each JSON response includes `query`, `standard`, `version`, `processing_time`, and a `results` array where every match contains `code`, `name`, `score` (0 to 1), and a reference `url`. Call `GET /standards` to list every active standard and edition name supported by [Classifast](/).

## FAQ

### Is UNSPSC the same as an HTS code?

No. UNSPSC is an 8-digit taxonomy for classifying purchased products and services in procurement, ERP, and spend analytics, whereas HTS (Harmonized Tariff Schedule) is a 10-digit U.S. customs classification built on the World Customs Organization's 6-digit Harmonized System for physical goods crossing borders. Services have UNSPSC codes, while HTS applies only to imported physical merchandise.

### How do I look up UNSPSC codes without downloading a spreadsheet?

You can search by plain-English product or service description using Classifast's free [UNSPSC Code Finder](/UNSPSC/), which returns ranked 8-digit `UNv260801` commodity codes with confidence scores in about a second without an account. You can also browse the hierarchy or search online in the public [UNGM UNSPSC directory](https://www.ungm.org/Public/UNSPSC).

### Which UNSPSC version does Classifast use?

Classifast's [UNSPSC Code Finder](/UNSPSC/) runs UNSPSC `UNv260801`, and its downloadable crosswalk files map `UNSPSC UNv260801.1` with `CPV 2008`. When calling the RapidAPI endpoint programmatically, the exact active edition is returned in the `version` field of every response and listed under `GET /standards`.
