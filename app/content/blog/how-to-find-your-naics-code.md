---
slug: how-to-find-your-naics-code
title: How Do I Find My NAICS Code? 2022 Guide | Classifast
h1: How Do I Find My NAICS Code?
description: Find your 6-digit 2022 NAICS code by primary business activity, check Schedule C Line B, verify on Census.gov, or search free by description.
date: 2026-12-26
author: Dmitry Matv
---
To find your NAICS code, match your primary revenue-generating activity to a 6-digit 2022 NAICS code, or copy the code from your last federal business tax return. Businesses do not apply for a NAICS code because the system is designed for self-coding. Pick the route below that fits your situation.

| Your situation | Fastest route | Where to go |
| --- | --- | --- |
| New business or LLC needing a code | Self-code by primary revenue activity | [Classifast NAICS Code Finder](/NAICS/) or U.S. Census Bureau 2022 NAICS search |
| Existing business with past tax filings | Pull the 6-digit code already on file | IRS Schedule C (Form 1040) Line B or federal business return |
| Looking up another company's NAICS code | Check federal contractor records, a paid directory, or classify its activity | [SAM.gov](https://sam.gov/) Entity Information, NAICS.com directory, or [Classifast NAICS Code Finder](/NAICS/) |
| Classifying a spreadsheet or CRM list | Automate plain-text lookups over JSON | [Classifast API on RapidAPI](https://rapidapi.com/DmitryMatv/api/classifast-api) |

## Step-by-step: how to find your 6-digit NAICS code

The North American Industry Classification System (NAICS) is built so business establishments can self-code rather than wait for a government assignment. Follow these four steps to pick the exact 6-digit 2022 code.

### 1. Write down your single primary revenue-generating activity

Describe what your business does in one plain sentence focused on how it earns most of its revenue. Be specific about your role in the supply chain: manufacturing, wholesale distribution, retail sales, construction contracting, and consulting sit in separate NAICS industries even when they deal with the same product.

If you run more than one location (establishment), classify each location by its own main activity.

### 2. Search in plain English for candidate 2022 NAICS codes

Keyword-only lookups miss valid matches when your wording differs from Census terminology. Paste your plain-English description into the free [Classifast NAICS Code Finder](/NAICS/) to get ranked 2022 NAICS matches with confidence scores in about a second, with no account required.

You can inspect live examples to see how plain-text descriptions map to 6-digit codes:

- [NAICS codes for home inspection](/NAICS/home_inspection/)
- [NAICS codes for mortgage broker](/NAICS/mortgage_broker/)
- [NAICS codes for moving services](/NAICS/moving_services/)
- [NAICS codes for towing company](/NAICS/towing_company/)

### 3. Verify the official definition and cross-references

Once you have one or two candidate codes, verify the full industry narrative, cross-references, and illustrative examples. As outlined in [OSHA FAQ 2-1](https://www.osha.gov/faq/2-1), you can do this on the U.S. Census Bureau NAICS main webpage in three ways:

1. **Keyword search:** Type a keyword describing your business into the search box for the most recent NAICS edition and review the matching primary business activities.
2. **Sector drill-down:** Open the complete NAICS structure, click the 2-digit Sector code that fits your business, and drill down to the 6-digit code to read its official definition, cross-references, and index items.
3. **SIC-to-NAICS conversion:** If you already know an older Standard Industrial Classification (SIC) code, download the Excel concordance between 1987 SIC and 2002 NAICS from the "Concordances" link on the Census Bureau NAICS webpage, or search by SIC code on [NAICS.com](https://www.naics.com/search/).

### 4. Confirm you have a full 6-digit 2022 U.S. national industry code

Check that your final code has six digits and belongs to the current 2022 NAICS revision. Broader 2- to 5-digit parent codes are valid hierarchy headers, but tax forms, loan applications, and federal contracting portals expect a 6-digit industry code.

NAICS is reviewed every five years in years ending in 2 or 7 by the Office of Management and Budget (OMB) Economic Classification Policy Committee. The 2022 edition is the active standard, with the next scheduled review set for 2027.

## How the 6-digit 2022 NAICS hierarchy works

Every 6-digit NAICS code narrows your business activity one level at a time from a broad economic sector down to a specific U.S. national industry. Here is how code `238310` (Drywall and Insulation Contractors) in Sector `23` (Construction) breaks down:

| Digits | Hierarchy level | Code | Title |
| --- | --- | --- | --- |
| 2 digits | Sector | `23` | Construction |
| 3 digits | Subsector | `238` | Specialty Trade Contractors |
| 4 digits | Industry Group | `2383` | Building Finishing Contractors |
| 5 digits | NAICS Industry | `23831` | Drywall and Insulation Contractors |
| 6 digits | U.S. National Industry | `238310` | Drywall and Insulation Contractors |

When the sixth digit is `0`, the U.S. industry matches the 5-digit North American industry shared with Canada and Mexico. When it is `1` through `9`, it identifies a U.S.-specific national industry, such as `221114` (Solar Electric Power Generation) inside Sector `22` (Utilities).

### Complete 20-sector 2022 NAICS reference table

If you are unsure which branch of the taxonomy covers your business, start with the 20 top-level sectors from the [2022 NAICS sector table](https://www.naics.com/search/):

| Sector code | Sector title |
| --- | --- |
| `11` | Agriculture, Forestry, Fishing and Hunting |
| `21` | Mining |
| `22` | Utilities |
| `23` | Construction |
| `31-33` | Manufacturing |
| `42` | Wholesale Trade |
| `44-45` | Retail Trade |
| `48-49` | Transportation and Warehousing |
| `51` | Information |
| `52` | Finance and Insurance |
| `53` | Real Estate Rental and Leasing |
| `54` | Professional, Scientific, and Technical Services |
| `55` | Management of Companies and Enterprises |
| `56` | Administrative and Support and Waste Management and Remediation Services |
| `61` | Educational Services |
| `62` | Health Care and Social Assistance |
| `71` | Arts, Entertainment, and Recreation |
| `72` | Accommodation and Food Services |
| `81` | Other Services (except Public Administration) |
| `92` | Public Administration |

## How to choose your primary NAICS code

Your **primary NAICS code** is the single 6-digit code that represents the activity generating the largest share of revenue for an establishment. For example, if a firm earns $650,000 from drywall installation and $150,000 from retail paint sales, its primary NAICS code is the drywall contracting code (`238310`), not paint retail.

For small businesses competing for federal contracts, the choice of primary NAICS code directly determines eligibility under Small Business Administration (SBA) size standards. According to the [SBA contracting guide](https://www.sba.gov/counseling/get-started/#basic-requirements):

- **Size standards vary by NAICS code:** SBA assigns a size standard to each NAICS code based on either employee count or annual receipts (including affiliates) to define the maximum size a business can be to qualify as small for a contract. Use SBA's Size Standards Tool or table of small business size standards to check your industry's threshold.
- **Multiple codes are allowed for contracting:** A business generally has one primary NAICS code, but it can also list multiple NAICS codes if it sells multiple products and services. Registering in the System for Award Management (SAM.gov) lets contracting officials find your business across the lines of work you offer.

For a full revenue-split worksheet, worked multi-activity examples, and agency rules across Census, IRS, SBA, and SAM.gov, see our guide on choosing your [primary NAICS code](/blog/primary-naics-code/).

## Where to find your existing NAICS code

If your business has already filed federal taxes or registered with a government agency, you can pull your existing 6-digit code instead of starting from scratch:

- **IRS Schedule C (Form 1040), Line B:** Sole proprietors and single-member LLCs report their 6-digit Principal Business or Professional Activity Code on Line B of Schedule C. The [IRS Schedule C instructions](https://www.irs.gov/instructions/i1040sc) list these Principal Business or Professional Activity Codes at the back of the instructions.
- **Federal business tax returns:** Corporations and partnerships list their 6-digit business activity code on the first page or schedule of their federal income tax return (Forms 1120, 1120-S, or 1065).
- **SAM.gov contractor profile:** Federal contractors registered on [SAM.gov](https://sam.gov/) can view their assigned 12-character Unique Entity Identifier (UEI) and all listed NAICS codes inside their entity registration profile.
- **Updating an agency-assigned code:** There is no central registry that updates your NAICS code across the government. Because federal and state agencies maintain separate business lists derived from your filings and surveys, contact the specific agency whose form shows the wrong code (such as the Department of Labor for an OSHA form).

## How to find the NAICS code for another company

There is no single public federal directory that lists the NAICS code for every private U.S. business. To look up another company's NAICS code, use one of these three practical methods:

1. **Search SAM.gov for federal contractors (free):** Open [SAM.gov](https://sam.gov/), select **Entity Information** in the domain dropdown, and search by legal business name or 12-character UEI. Active federal contractor registrations display the entity's primary and secondary NAICS codes publicly.

![Official SAM.gov homepage showing the Entity Information and Contracting links](/media/how-do-i-find-my-naics-code-79345115/official-sam-gov-homepage-showing-the-entity-inf-b8459c1a.webp)

*Source: [SAM.gov](https://sam.gov/)*

2. **Use a commercial business directory (paid):** Private data compilers maintain NAICS and SIC assignments for U.S. businesses. For example, the [NAICS.com US Company Lookup Tool](https://www.naics.com/search/) lets you purchase individual company records from a database of over 19 million U.S. business listings, including NAICS and SIC codes, sales, and employee counts.
3. **Classify the company's public description (free or automated):** When a private company is not registered on SAM.gov and you do not want to buy a directory record, copy its "About" summary or product description into the [Classifast NAICS Code Finder](/NAICS/) to get ranked 2022 NAICS codes.

### Automating bulk NAICS lookups via API

If you are enriching a CRM export, vendor master file, or lead list, you can classify plain-text company descriptions programmatically through the [Classifast API on RapidAPI](https://rapidapi.com/DmitryMatv/api/classifast-api) (part of [Classifast](/), which covers 14 international classification standards).

The `GET /classify` endpoint accepts `query`, `standard=NAICS`, and optional `top_k` (1 to 100, default 3) and `version` (`2022 NAICS`) query parameters:

```python
import requests

RAPIDAPI_HOST = "<rapidapi-host-from-classifast-api-listing>"
RAPIDAPI_KEY = "<your-rapidapi-key>"

response = requests.get(
    f"https://{RAPIDAPI_HOST}/classify",
    headers={
        "x-rapidapi-host": RAPIDAPI_HOST,
        "x-rapidapi-key": RAPIDAPI_KEY,
    },
    params={
        "query": "Commercial drywall hanging, taping, and building insulation contractor",
        "standard": "NAICS",
        "top_k": 5,
        "version": "2022 NAICS",
    },
    timeout=20,
)
response.raise_for_status()
data = response.json()

for match in data["results"]:
    print(match["code"], match["name"], round(match["score"], 3))
```

Each response returns `query`, `standard`, `version`, `processing_time`, and a `results` array where every entry contains `code`, `name`, `score` (0 to 1), and a reference `url`.

## FAQ

### Does my LLC have a NAICS code?

An LLC is not automatically issued a NAICS code when you form it with your state. You select the 6-digit 2022 NAICS code that matches your LLC's primary revenue-generating activity when you file federal taxes (such as Schedule C Line B for a single-member LLC), apply for a business loan, or register for government contracting.

### Is NAICS code lookup free?

Yes. Self-coding your own business activity is free through the U.S. Census Bureau NAICS search, [Classifast's NAICS Code Finder](/NAICS/), and [SAM.gov](https://sam.gov/) for registered federal contractors. You only pay if you buy a third-party company directory record (such as NAICS.com's commercial lookup database) or subscribe to high-volume API or Pro features.

### Is a NAICS code the same as an EIN?

No. An Employer Identification Number (EIN) is a unique 9-digit federal tax ID issued by the IRS to identify your specific business entity. A NAICS code is a shared 6-digit industry classification code that describes what your business does, so thousands of businesses in the same industry use the same NAICS code.

### Do I need a NAICS code for my business?

Yes, in practice nearly every U.S. business needs a 6-digit NAICS code. You enter it on federal business tax returns (including IRS Schedule C Line B), SBA loan applications, commercial insurance applications, and SAM.gov registrations for federal contracting.

### Can a business have more than one NAICS code?

A single business establishment has only one primary NAICS code for U.S. Census Bureau statistical reporting, based on the activity that generates the most revenue. However, for federal contracting and other agency registrations, platforms such as SAM.gov allow you to list multiple NAICS codes if your business sells several distinct products or services.
