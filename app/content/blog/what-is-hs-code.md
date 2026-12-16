---
slug: what-is-hs-code
title: What is an HS code? Structure and lookup | Classifast
h1: What is an HS code? How the Harmonized System works
description: Learn what an HS code is, how its 6-digit Chapter, Heading, and Subheading structure works, how it differs from HTS and CN, and how to find your product code.
date: 2026-12-16
---
An HS code is a 6-digit international number from the Harmonized System, maintained by the World Customs Organization to classify traded goods for customs tariffs and trade statistics. Countries share these first six digits before adding national extensions. You can look up or verify codes in seconds with the [Classifast HS Code Finder](/HS/).

## What an HS code is and how its 6-digit structure works

The [World Customs Organization (WCO) Harmonized System](https://www.wcoomd.org/en/topics/nomenclature/overview/what-is-the-harmonized-system.aspx), formally the Harmonized Commodity Description and Coding System, organizes physical merchandise into more than 5,000 commodity groups. More than 200 countries and economies use the system as the basis for customs tariffs and international trade statistics, covering over 98% of internationally traded goods.

The current [HS 2022 nomenclature](https://www.wcoomd.org/en/topics/nomenclature/instrument-and-tools/hs-nomenclature-2022-edition.aspx) is the seventh edition, effective 1 January 2022, and is interpreted through the WCO's five-volume Explanatory Notes. Every 6-digit HS code narrows a product through three hierarchical levels of two digits each, as illustrated in the [European Commission's Combined Nomenclature guide](https://taxation-customs.ec.europa.eu/customs/common-customs-tariff-cct/tariff-classification-goods/combined-nomenclature_en):

| Level | Digit pattern | Example code | Description |
| --- | --- | --- | --- |
| Chapter | 2 digits (`XX`) | `18` | Cocoa and Cocoa Preparations |
| Heading | 4 digits (`XXYY`) | `1806` | Chocolate and other food preparations containing cocoa |
| Subheading | 6 digits (`XXYY ZZ`) | `1806 10` | Cocoa powder, containing added sugar or sweetening matter |

Reading the digits from left to right moves from the broad commodity group (`18`) to the specific product category (`1806`) and finally to the 6-digit international subheading (`1806 10`). Customs authorities then append additional digits to the 6-digit base to set national duty rates and statistical tracking.

## How to find the HS code for a product

Searching official tariff schedules manually is slow when product catalogs use brand names or retail descriptions instead of legal customs terminology. Semantic classification matches plain-text item descriptions directly to the 6-digit HS nomenclature.

1. **Describe the product by material and function.** Open the [HS Code Finder](/HS/) and enter what the item is made of and what it does. For example, you can inspect live semantic lookups for a [smartphone](/HS/smartphone/), [coffee beans](/HS/coffee_beans/), or a [cotton t-shirt](/HS/cotton_t-shirt/) to see how descriptions map to ranked 6-digit subheadings with confidence scores.
2. **Verify an existing 6-digit code.** If a supplier or freight forwarder gives you a code, paste the 6-digit number directly into the same search box. Exact ID lookup returns the official entry so you can confirm the subheading matches your product.
3. **Check set rules and binding rulings for edge cases.** Composite goods, mixtures, and retail sets follow Rule 3 of the General Rules of Interpretation (GRI), which sets a three-step process for determining the right code. For hard-to-classify US imports, the [U.S. International Trade Administration guide](https://www.trade.gov/harmonized-system-hs-codes) recommends checking CBP's Customs Rulings Online Search System (CROSS) database for legally binding HTS rulings whose first six digits give the matching HS subheading.
4. **Automate bulk SKU classification via API.** Logistics and e-commerce teams classifying large product catalogs can call Classifast's RapidAPI endpoint `GET /api/v1/rapid/classify` with `standard=HS`, a URL-encoded `query` description, and an optional `top_k` parameter to receive ranked JSON matches and confidence scores programmatically.

## HS code vs HTS code vs CN code

Importers and exporters rarely file a bare 6-digit HS code on a national customs declaration. Instead, each destination extends the shared 6-digit HS subheading into its own tariff schedule:

| Standard | Digits | Maintained by | Primary use |
| --- | --- | --- | --- |
| [HS](/HS/) | 6 digits | World Customs Organization (WCO) | International customs base and trade statistics |
| [HTS](/HTS/) | 10 digits (first 6 are HS) | U.S. International Trade Commission (USITC) | US import declarations and tariff rates |
| [CN](/CN/) | 8 digits (first 6 are HS) | European Commission | EU customs declarations and Common Customs Tariff |

For goods exported out of the United States, shippers use the 10-digit Schedule B number administered by the U.S. Census Bureau rather than the import HTS code. Although the final four digits of a US HTS number and a Schedule B number can differ for the same physical item, the first six digits are always the same HS subheading.

In the European Union, the Combined Nomenclature adds two digits to the 6-digit HS code and is updated every year in the EU's Official Journal. Using the cocoa example above, HS subheading `1806 10` extends to EU CN code `1806 10 15` for cocoa powder containing no sucrose or less than 5% by weight of sucrose or isoglucose. You can search HS, HTS, CN, and 11 other classification standards on [Classifast](/).

## Common HS code mistakes to avoid on customs forms

Accurate classification prevents customs holds, incorrect duty assessments, and compliance delays. Watch for four frequent errors when preparing shipping paperwork:

- **Classifying by marketing copy instead of physical attributes.** Customs schedules group goods by material composition, processing stage, and primary function rather than retail branding.
- **Filing a 6-digit HS code when a national extension is required.** US imports require a full 10-digit [HTS code](/HTS/), US exports require a 10-digit Schedule B number, and EU declarations require an 8-digit [CN code](/CN/).
- **Splitting boxed sets into individual parts.** Per trade.gov guidance, an unassembled bicycle sold in one box with its frame, handlebars, pedals, and seat is classified as a single bicycle rather than separate components. Mixed sets follow GRI Rule 3, while textile and apparel sets follow GRI Chapter 50, Note 14.
- **Reusing codes from retired editions.** Subheadings are split, merged, or renumbered when new WCO editions take effect, so legacy SKU tables should be checked against HS 2022.

## FAQ

### What is meant by HS code?

HS stands for Harmonized System, the short name for the Harmonized Commodity Description and Coding System. Governments and businesses use this 6-digit code not only to assess import duties, but also to apply rules of origin, monitor controlled goods, enforce quota controls, and compile global trade statistics.

### Are HS codes the same in every country?

The first six digits are uniform across the more than 200 countries and economies that apply the WCO Harmonized System, so a product's 6-digit subheading stays identical across borders. Any digits beyond the sixth are country-specific or regional extensions, such as 8-digit EU CN codes and 10-digit US HTS or Schedule B numbers.

### Do I need an HS code to ship internationally?

Yes. Commercial cross-border shipments require an HS code or the destination's extended tariff code on customs paperwork, including the commercial invoice, shipper's letter of instructions, and certificate of origin. For US exports, shippers must also report the 10-digit Schedule B number in the Automated Export System (AES) when a shipment exceeds $2,500 in value or requires a license.

### How often are HS codes updated?

The WCO Harmonized System Committee updates the international HS nomenclature every 5 to 6 years to reflect new technologies and changes in global trade patterns, with HS 2022 as the seventh edition. National tariff extensions change more often: the European Commission publishes an updated Combined Nomenclature every year in the EU's Official Journal.
