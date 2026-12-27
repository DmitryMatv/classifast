---
slug: sic-vs-naics
title: SIC vs NAICS Codes: Differences & When to Use | Classifast
h1: SIC vs NAICS Codes: Key Differences and When to Use Each
description: Compare 4-digit US SIC vs 6-digit 2022 NAICS and 5-digit UK SIC codes. See when each applies, how to convert between them, and search NAICS or UK SIC free.
date: 2026-12-27
author: Dmitry Matv
---
Use a 6-digit 2022 NAICS code for current U.S. tax, SBA, federal contracting, and OSHA recordkeeping filings. Use a legacy 4-digit US SIC code only when a commercial database or older form explicitly asks for it, and use a 5-digit UK SIC code for UK Companies House filings.

| Feature | 4-digit US SIC (1987) | 6-digit 2022 NAICS | 5-digit UK SIC (2007 / 2026) |
| --- | --- | --- | --- |
| **Region / authority** | United States (legacy federal standard; reference index maintained by OSHA) | United States, Canada, Mexico (OMB / U.S. Census Bureau / StatCan / INEGI) | United Kingdom (Companies House for filings; ONS for statistics) |
| **Digit length** | 4 digits (plus Division letter A-J) | 6 digits | 5 digits (plus Section letter) |
| **Hierarchy levels** | 4 levels (Division, Major Group, Industry Group, Industry) | 5 levels (Sector, Subsector, Industry Group, NAICS Industry, U.S. National Industry) | 5 levels (Section, Division, Group, Class, Subclass) |
| **Grouping principle** | Mix of production and market/demand groupings from 1987 | Consistent production-process grouping across 20 sectors | Economic activity aligned with UN ISIC / EU NACE |
| **Revision schedule** | Last revised in 1987 | Reviewed every 5 years (years ending in 2 and 7; next review 2027) | UK SIC 2007 active for filings; UK SIC 2026 published November 2026 |
| **Active use cases** | Commercial U.S. business databases, legacy CRM/ERP fields, historical research | IRS tax returns, SBA size standards, SAM.gov contracting, OSHA recordkeeping | Companies House incorporations and confirmation statements; ONS statistics |
| **Free lookup** | [OSHA 1987 SIC Manual](https://www.osha.gov/data/sic-manual) | [Classifast NAICS Code Finder](/NAICS/) | [Classifast UK SIC Code Finder](/UK-SIC/) |

## Key differences between SIC and NAICS codes

NAICS replaced the 1987 US SIC system to reflect a modern service and technology economy with a deeper, more consistent hierarchy. While legacy US SIC groups businesses into 10 lettered Divisions and 4-digit codes, 2022 NAICS organizes establishments into 20 two-digit sectors and 6-digit national industries.

The structural differences show up in three places:

- **Code depth and granularity:** A 4-digit US SIC code stops at the fourth digit, which forces newer activities into broad catch-all categories. A 6-digit NAICS code adds two extra digits so Canada, Mexico, and the United States share a 5-digit North American industry while the sixth digit captures U.S.-specific national industries.
- **Sector coverage:** Per the [OSHA 1987 SIC Manual](https://www.osha.gov/data/sic-manual), legacy US SIC uses Divisions A through J with 2-digit Major Groups such as `01`-`09` (Agriculture, Forestry, and Fishing), `15`-`17` (Construction), and `20`-`39` (Manufacturing). Per the [NAICS.com 20-sector table](https://www.naics.com/search/), 2022 NAICS expands top-level coverage to 20 sectors from `11` (Agriculture, Forestry, Fishing and Hunting) through `92` (Public Administration), giving dedicated sectors to `51` (Information), `54` (Professional, Scientific, and Technical Services), and `62` (Health Care and Social Assistance).
- **Update cadence:** Legacy US SIC has not been revised since 1987. NAICS is reviewed every five years in years ending in 2 and 7 by the Office of Management and Budget (OMB) Economic Classification Policy Committee, making 2022 the active standard ahead of the 2027 review.

The table below compares how a construction trade fits into the 4-digit US SIC structure versus the 6-digit 2022 NAICS hierarchy:

| Hierarchy level | 4-digit US SIC (1987) | 6-digit 2022 NAICS |
| --- | --- | --- |
| **Top grouping** | Division C: Construction | Sector `23`: Construction |
| **Level 2** | Major Group `17`: Construction Special Trade Contractors | Subsector `238`: Specialty Trade Contractors |
| **Level 3** | 3-digit Industry Group (e.g., `174`) | Industry Group `2383`: Building Finishing Contractors |
| **Level 4** | 4-digit Industry (finest level) | NAICS Industry `23831`: Drywall and Insulation Contractors |
| **Level 5** | None (stops at 4 digits) | U.S. National Industry `238310`: Drywall and Insulation Contractors |

## Are legacy US SIC codes still used?

Yes, 4-digit US SIC codes still appear in commercial databases and older software, even though federal filings use 2022 NAICS. You will still encounter legacy US SIC in three main places:

- **Commercial U.S. business and marketing databases:** Private business data compilers store both NAICS and SIC codes for prospecting, credit scoring, and industry segmentation. For example, [NAICS Association's NAICS and SIC identification tools](https://www.naics.com/search/) pair keyword and code lookups with a 20-sector U.S. business entity drill-down table whose listed sector counts total about 18.4 million.
- **Historical OSHA reference lookups:** OSHA still hosts the searchable [1987 Standard Industrial Classification (SIC) Manual](https://www.osha.gov/data/sic-manual) as a reference index. However, for current OSHA Recordkeeping under Standard `1904.2`, [OSHA FAQ 2-1](https://www.osha.gov/faq/2-1) directs employers to determine their NAICS code using the most recent NAICS edition on the U.S. Census Bureau NAICS webpage.
- **Legacy CRM, ERP, and vendor master records:** Older enterprise databases often keep a 4-digit `SIC` column populated from historical data appends or long-standing supplier onboarding forms.

If you are filling out a U.S. federal tax return, SBA loan form, or SAM.gov registration today, use 6-digit 2022 NAICS. For a complete U.S. filing guide covering Schedule C Line B and SBA size standards, see [How Do I Find My NAICS Code?](/blog/how-to-find-your-naics-code/).

## US SIC vs UK SIC: avoid mixing the two systems

A frequent mistake in international databases is treating "SIC" as one global standard. Legacy 4-digit US SIC and 5-digit UK SIC are completely separate classification systems with different digit lengths, authorities, and rules:

- **UK SIC 2007 (active for Companies House filings):** UK companies must select a 5-digit code strictly from the [Companies House condensed SIC 2007 list](https://resources.companieshouse.gov.uk/sic/) when incorporating or submitting confirmation statements, or the filing may be rejected. Companies House covers 731 five-digit codes, including dedicated filing codes for dormant companies (`99999`), non-trading companies (`74990`), and residents property management (`98000`).
- **UK SIC 2026 (new ONS statistical edition):** The Office for National Statistics published [UK SIC 2026](https://www.ons.gov.uk/methodology/classificationsandstandards/ukstandardindustrialclassificationofeconomicactivities/uksic2026) (last updated 1 December 2026), expanding the UK taxonomy from 731 codes to 936 five-digit codes aligned with ISIC Rev. 5 and NACE Rev. 2.1. ONS provides official Excel correspondence tables between UK SIC 2007 and UK SIC 2026, and since 20 September 2019 no longer handles individual company requests to assign a SIC code.

Never paste a 4-digit US SIC code into a UK Companies House form or vice versa. If you need a UK code, search both UK SIC 2007 and UK SIC 2026 directly on the [Classifast UK SIC Code Finder](/UK-SIC/), or compare UK SIC alongside EU NACE, UN ISIC, and India NIC in the [Industry Codes Guide](/blog/industry-codes/).

## How to convert between SIC and NAICS codes

Legacy 1987 US SIC and 2022 NAICS do not convert one-to-one. Because NAICS split broad 1987 manufacturing and service groups into separate industries and added new sectors across its five-year revisions, one 4-digit US SIC code frequently maps to multiple 6-digit NAICS codes, and several SIC codes can merge into one NAICS code.

Follow one of three verified methods depending on what you have:

1. **Follow the official Census concordance chain (SIC to NAICS):** As documented in [OSHA FAQ 2-1](https://www.osha.gov/faq/2-1), download the official 1987 SIC to 2002 NAICS Excel concordance from the "Concordances" link on the U.S. Census Bureau NAICS main webpage. Then step the resulting 2002 NAICS code forward through subsequent five-year NAICS concordance tables (2007, 2012, 2017, and 2022) to confirm whether the code stayed the same, split, or merged.
2. **Cross-check with an indexed lookup tool (both directions):** When you need a quick SIC-to-NAICS or NAICS-to-SIC crosswalk for a marketing list or legacy CRM field, search the code in the [NAICS.com identification tools](https://www.naics.com/search/) and read the full industry title to confirm the match still describes the business.
3. **Reclassify from the plain-text business description (skip lossy crosswalks):** When a 4-digit SIC code maps to three or four different 2022 NAICS codes, a static crosswalk cannot tell which branch fits the company. Instead, paste the company's plain-English business description into the free [Classifast NAICS Code Finder](/NAICS/) to get ranked 2022 NAICS matches with confidence scores in about a second, with no account required.

You can see how plain-text descriptions resolve directly to 6-digit 2022 NAICS codes in these live lookups:

- [NAICS codes for home inspection](/NAICS/home_inspection/)
- [NAICS codes for mortgage broker](/NAICS/mortgage_broker/)
- [NAICS codes for plastic injection molding](/NAICS/plastic_injection_molding/)

[Classifast](/) covers 2022 NAICS, UK SIC (2007 and 2026), and 12 other active international classification standards, but it does not index legacy 4-digit US SIC. Use the official OSHA manual or NAICS.com tools when a form specifically demands a 1987 US SIC code, and use Classifast when migrating to 2022 NAICS or UK SIC.

## Migrating legacy SIC datasets to 2022 NAICS via API

If your CRM, ERP, or vendor master file still carries outdated or ambiguous 4-digit US SIC codes, reclassifying from each company's plain-text description avoids the many-to-many errors of static SIC-to-NAICS crosswalk tables.

You can automate this migration with the [Classifast API on RapidAPI](https://rapidapi.com/DmitryMatv/api/classifast-api). The `GET /classify` endpoint accepts `query`, `standard` (`NAICS` or `UK-SIC`), optional `top_k` (1 to 100, default 3), and `version`:

```python
import requests

RAPIDAPI_HOST = "<rapidapi-host-from-classifast-api-listing>"
RAPIDAPI_KEY = "<your-rapidapi-key>"

records = [
    {"id": "acct-101", "country": "US", "description": "Custom plastic injection molding for automotive parts"},
    {"id": "acct-102", "country": "US", "description": "Residential mortgage broker originating home loans"},
    {"id": "acct-103", "country": "UK", "description": "B2B software consultancy and custom cloud engineering"},
]

for record in records:
    is_uk = record["country"] == "UK"
    standard = "UK-SIC" if is_uk else "NAICS"
    version = "UK SIC 2007" if is_uk else "2022 NAICS"

    response = requests.get(
        f"https://{RAPIDAPI_HOST}/classify",
        headers={
            "x-rapidapi-host": RAPIDAPI_HOST,
            "x-rapidapi-key": RAPIDAPI_KEY,
        },
        params={
            "query": record["description"],
            "standard": standard,
            "version": version,
            "top_k": 3,
        },
        timeout=20,
    )
    response.raise_for_status()
    top = response.json()["results"][0]
    print(f"{record['id']} -> {standard}: {top['code']} ({top['name']}, score={round(top['score'], 3)})")
```

Each response returns `query`, `standard`, `version`, `processing_time`, and a `results` array where every match includes `code`, `name`, `score` (0 to 1), and a reference `url`.

## FAQ

### Should I use SIC or NAICS on U.S. business and compliance forms?

Use a 6-digit 2022 NAICS code for U.S. federal tax returns, SBA loan and size-standard determinations, SAM.gov contractor registrations, and OSHA recordkeeping under Standard `1904.2`. Use a 4-digit US SIC code only when a legacy form, commercial directory, or internal database explicitly asks for SIC.

### How do I convert a NAICS code to a SIC code?

Start by looking up your 6-digit 2022 NAICS code in the [NAICS.com identification tools](https://www.naics.com/search/) or tracing backward through the U.S. Census Bureau NAICS concordance tables to 2002 NAICS and then to 1987 SIC. Always read the target 4-digit description in the [OSHA 1987 SIC Manual](https://www.osha.gov/data/sic-manual) before saving it, because many modern software and service NAICS codes map back to broad 1987 SIC catch-all categories.

### Why does one SIC code map to multiple NAICS codes?

Legacy US SIC was frozen in 1987 with 4 digits and 10 Divisions, whereas 2022 NAICS uses 6 digits and 20 sectors grouped by production process. When NAICS separated activities that shared a single 1987 SIC bucket (such as manufacturing versus distribution, or distinct IT and professional services), one 4-digit SIC code split into several 6-digit NAICS codes.

### Can I use a 4-digit US SIC code for UK Companies House?

No. UK Companies House requires a 5-digit code from its [condensed UK SIC 2007 list](https://resources.companieshouse.gov.uk/sic/) and may reject filings that submit an unrecognized code. Use the [Classifast UK SIC Code Finder](/UK-SIC/) to locate the valid 5-digit UK SIC 2007 code for your company's activity, or `99999` if the company is dormant.
