# Retrieval Findings Report

## 1. Experiment Overview

| Field | Value |
|---|---|
| Dataset | `D:\y3\ragLearn\poc_framework\datasets\finance_reports\pdfs` |
| Documents Extracted | 6 |
| Total Pages | 421 |
| Total Chunks | 521 |
| Embedding Model | `BAAI/bge-m3` |
| Embedding Shape | `[521, 1024]` |
| Reranker Model | `BAAI/bge-reranker-v2-m3` |
| Retrieval `top_k` / `rrf_k` | 10 / 60 |
| Execution Time | 36.39s |
| Process RAM | 3262.67 MB (System 79.4%) |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU (Allocated: 2175.23 MB, Reserved: 3006.0 MB) |

## 2. Evaluation Metrics Comparison

Evaluated on **30** questions.

| Method | recall@5 | precision@5 | ndcg@5 | recall@10 | precision@10 | ndcg@10 | mrr |
|---|---|---|---|---|---|---|---|
| `dense` | 0.8167 | 0.1867 | 0.6891 | 0.9167 | 0.1033 | 0.7193 | 0.6590 |
| `bm25` | 0.9167 | 0.2067 | 0.8189 | 0.9667 | 0.1100 | 0.8380 | 0.7972 |
| `hybrid` | 0.9167 | 0.2067 | 0.8230 | 0.9500 | 0.1067 | 0.8341 | 0.8131 |
| `reranked` | 0.9500 | 0.2133 | 0.8222 | 0.9500 | 0.1067 | 0.8222 | 0.7917 |

**Highest MRR:** `hybrid` (0.8131)

### First Relevant Chunk Rank by Question

| # | Question | `dense` | `bm25` | `hybrid` | `reranked` |
|---|---|---|---|---|---|
| 1 | What were Apple's total net sales and gross margin for the twelve months ended September 28, 2024? | 1 | 1 | 1 | 1 |
| 2 | What were Apple's net income, depreciation and amortization, and share-based compensation expense on the FY24 cash flow statement? | 1 | 6 | 1 | 1 |
| 3 | What were Apple's cash and cash equivalents, current marketable securities, accounts receivable, and total current assets as of September 28, 2024? | 1 | 2 | 1 | 1 |
| 4 | What was Apple's Non-GAAP adjustment to provision for income taxes for the three and twelve months ended September 28, 2024? | 1 | 1 | 1 | 1 |
| 5 | What were MSCI's operating revenues, operating income, net income, and diluted EPS in 2024? | 2 | 4 | 1 | 1 |
| 6 | Which reporting units were included in MSCI's July 1, 2024 annual goodwill impairment test and what was the conclusion? | 1 | 1 | 1 | 3 |
| 7 | What does MSCI identify as its two biggest competitive advantages, and how did its outstanding shares change from F2020 to F2024? | 1 | 1 | 1 | 1 |
| 8 | How do asset managers and investors use the MSCI ESG Manager platform and MSCI Climate Solutions? | 1 | 2 | 1 | 1 |
| 9 | What business and intellectual property risks related to artificial intelligence does MSCI highlight in its 2024 Annual Report? | 10 | Miss | Miss | Miss |
| 10 | What does MSCI mean by Run Rate and why is Subscription Sales an important operating metric? | 2 | 1 | 1 | 2 |
| 11 | How much authorization remained available under MSCI's stock repurchase program as of February 6, 2025? | 8 | 1 | 4 | 1 |
| 12 | What was BeiGene's net inventory breakdown (raw materials, work in process, and finished goods) as of December 31, 2024? | Miss | 1 | 3 | 2 |
| 13 | How was BeiGene's cash, cash equivalents and restricted cash broken down by currency as of December 31, 2024, and by how much did accounts receivable increase? | 1 | 1 | 1 | 1 |
| 14 | What were BeiGene's long-term debt, total non-current liabilities, and total liabilities as of December 31, 2024 compared to 2023? | 5 | 1 | 1 | 4 |
| 15 | What were the beginning balance, current-year additions, and ending balance of BeiGene's gross unrecognized tax benefits for 2024? | 1 | 1 | 1 | 1 |
| 16 | How large is BeiGene's global clinical team and what operational advantage does it provide for clinical trials? | 2 | 1 | 1 | 1 |
| 17 | How many In-Plant programs and installed vending units did MSC Industrial Supply have at the end of FY24? | 5 | 1 | 1 | 1 |
| 18 | What annual cost savings did MSC's SKU consolidation achieve for the cleaner and degreaser products? | 1 | 1 | 1 | 1 |
| 19 | How large is the North American MRO market directly addressable by MSC and approximately how many distributors exist in the US? | 1 | 1 | 1 | 1 |
| 20 | Why does MSC management consider Free Cash Flow (FCF) useful, and what limitations of FCF do they note? | 3 | 2 | 3 | 2 |
| 21 | How are cash equivalents and investments managed and held for the City of El Paso Employees Retirement Trust according to Note 3? | 1 | 2 | 1 | 1 |
| 22 | Which experience study period were the City of El Paso Employees Retirement Trust actuarial assumptions based on, and when were the new assumptions implemented? | Miss | 2 | 7 | 3 |
| 23 | How are internal controls evaluated and reviewed for the City of El Paso Employees Retirement Trust? | 1 | 1 | 1 | 2 |
| 24 | In Note 4 of the El Paso ACFR, what were the August 31, 2023 fair values and hierarchy level of the Large Cap Index and Large Cap Dynamic bank collective investment funds? | 2 | 2 | 2 | 1 |
| 25 | What is the maximum share of a private equity pooled or fund-of-funds vehicle that CEPERT investments should represent under its investment guidelines? | 1 | 1 | 1 | 1 |
| 26 | How can a retiring member convert unused sick leave into service under Schedule B of the City of El Paso Employees Retirement Trust? | 5 | 2 | 2 | 2 |
| 27 | When and between which parties did the Rwanda Public Finance Management Reform Project originate, and what strategic plan did the credit support? | 1 | 1 | 1 | 1 |
| 28 | What was management's comment in the Rwanda PFM Reform Project compliance audit report regarding monitoring implementation of audit recommendations? | 9 | 1 | 3 | 3 |
| 29 | How are loans acquired directly by a public entity treated and how are inventories defined in the Rwanda PFM Reform Project audited financial statements? | 1 | 1 | 1 | 1 |
| 30 | Under which constitutional article and law does the Office of the Auditor General of Rwanda conduct the audit of the Public Finance Management Reform Project? | 2 | 1 | 1 | 1 |

## 3. Sample Top-1 Retrieval Comparison

| # | Query | Dense Top-1 | BM25 Top-1 | Hybrid Top-1 | Reranked Top-1 |
|---|---|---|---|---|---|
| 1 | What were Apple's total net sales and gross margin for the twelve months ended September 28, 2024? | `6a2aa76fdfcf678c` (FY24_Q4_Consolidated_Financial_Statements.pdf, p.1) | `6a2aa76fdfcf678c` (FY24_Q4_Consolidated_Financial_Statements.pdf, p.1) | `6a2aa76fdfcf678c` (FY24_Q4_Consolidated_Financial_Statements.pdf, p.1) | `6a2aa76fdfcf678c` (FY24_Q4_Consolidated_Financial_Statements.pdf, p.1) |
| 2 | What were Apple's net income, depreciation and amortization, and share-based compensation expense on the FY24 cash flow statement? | `983de93fb30e4dfb` (FY24_Q4_Consolidated_Financial_Statements.pdf, p.3) | `bb164934b5af18bb` (MSC_General_Investor_Presentation_Fiscal_2024_Q4.pdf, p.17) | `983de93fb30e4dfb` (FY24_Q4_Consolidated_Financial_Statements.pdf, p.3) | `983de93fb30e4dfb` (FY24_Q4_Consolidated_Financial_Statements.pdf, p.3) |
| 3 | What were Apple's cash and cash equivalents, current marketable securities, accounts receivable, and total current assets as of September 28, 2024? | `c3d71c04352e609f` (FY24_Q4_Consolidated_Financial_Statements.pdf, p.2) | `983de93fb30e4dfb` (FY24_Q4_Consolidated_Financial_Statements.pdf, p.3) | `c3d71c04352e609f` (FY24_Q4_Consolidated_Financial_Statements.pdf, p.2) | `c3d71c04352e609f` (FY24_Q4_Consolidated_Financial_Statements.pdf, p.2) |
| 4 | What was Apple's Non-GAAP adjustment to provision for income taxes for the three and twelve months ended September 28, 2024? | `139697ee914a7f52` (FY24_Q4_Consolidated_Financial_Statements.pdf, p.4) | `139697ee914a7f52` (FY24_Q4_Consolidated_Financial_Statements.pdf, p.4) | `139697ee914a7f52` (FY24_Q4_Consolidated_Financial_Statements.pdf, p.4) | `139697ee914a7f52` (FY24_Q4_Consolidated_Financial_Statements.pdf, p.4) |
| 5 | What were MSCI's operating revenues, operating income, net income, and diluted EPS in 2024? | `28ed17a7c152c708` (MSCI 2024 Annual Report.pdf, p.4) | `87b8035956b680fd` (MSCI 2024 Annual Report.pdf, p.92) | `66fe1516454cb423` (MSCI 2024 Annual Report.pdf, p.81) | `66fe1516454cb423` (MSCI 2024 Annual Report.pdf, p.81) |
| 6 | Which reporting units were included in MSCI's July 1, 2024 annual goodwill impairment test and what was the conclusion? | `21fbff1ab0d063e5` (MSCI 2024 Annual Report.pdf, p.88) | `21fbff1ab0d063e5` (MSCI 2024 Annual Report.pdf, p.88) | `21fbff1ab0d063e5` (MSCI 2024 Annual Report.pdf, p.88) | `e782fe439cd6ea3b` (MSCI 2024 Annual Report.pdf, p.57) |
| 7 | What does MSCI identify as its two biggest competitive advantages, and how did its outstanding shares change from F2020 to F2024? | `1e248c88ddb0bae6` (MSCI 2024 Annual Report.pdf, p.9) | `1e248c88ddb0bae6` (MSCI 2024 Annual Report.pdf, p.9) | `1e248c88ddb0bae6` (MSCI 2024 Annual Report.pdf, p.9) | `1e248c88ddb0bae6` (MSCI 2024 Annual Report.pdf, p.9) |
| 8 | How do asset managers and investors use the MSCI ESG Manager platform and MSCI Climate Solutions? | `b372ae6c48dc0312` (MSCI 2024 Annual Report.pdf, p.25) | `80fb20e7a53c8f39` (MSCI 2024 Annual Report.pdf, p.24) | `b372ae6c48dc0312` (MSCI 2024 Annual Report.pdf, p.25) | `b372ae6c48dc0312` (MSCI 2024 Annual Report.pdf, p.25) |
| 9 | What business and intellectual property risks related to artificial intelligence does MSCI highlight in its 2024 Annual Report? | `9d48fa71afec6474` (MSCI 2024 Annual Report.pdf, p.7) | `9d48fa71afec6474` (MSCI 2024 Annual Report.pdf, p.7) | `9d48fa71afec6474` (MSCI 2024 Annual Report.pdf, p.7) | `9d48fa71afec6474` (MSCI 2024 Annual Report.pdf, p.7) |
| 10 | What does MSCI mean by Run Rate and why is Subscription Sales an important operating metric? | `292b516dc3f546cf` (MSCI 2024 Annual Report.pdf, p.69) | `99605e7d010787d1` (MSCI 2024 Annual Report.pdf, p.56) | `99605e7d010787d1` (MSCI 2024 Annual Report.pdf, p.56) | `4066dd5678271952` (MSCI 2024 Annual Report.pdf, p.56) |
| 11 | How much authorization remained available under MSCI's stock repurchase program as of February 6, 2025? | `15a179ba3352ed73` (MSCI 2024 Annual Report.pdf, p.51) | `b2e6fbbef8bc6d55` (MSCI 2024 Annual Report.pdf, p.73) | `306918c3957c0b39` (MSCI 2024 Annual Report.pdf, p.100) | `b2e6fbbef8bc6d55` (MSCI 2024 Annual Report.pdf, p.73) |
| 12 | What was BeiGene's net inventory breakdown (raw materials, work in process, and finished goods) as of December 31, 2024? | `e1efd7785e6d7987` (2025032701037.pdf, p.1) | `1ccaa17248233db7` (2025032701037.pdf, p.18) | `a2bace1e40bdc30d` (2025032701037.pdf, p.15) | `de0f6a4b84536c25` (2025032701037.pdf, p.9) |
| 13 | How was BeiGene's cash, cash equivalents and restricted cash broken down by currency as of December 31, 2024, and by how much did accounts receivable increase? | `ef115d2ee45facec` (2025032701037.pdf, p.55) | `ef115d2ee45facec` (2025032701037.pdf, p.55) | `ef115d2ee45facec` (2025032701037.pdf, p.55) | `ef115d2ee45facec` (2025032701037.pdf, p.55) |
| 14 | What were BeiGene's long-term debt, total non-current liabilities, and total liabilities as of December 31, 2024 compared to 2023? | `f82782c3fdea321c` (2025032701037.pdf, p.57) | `e358af0606d197c7` (2025032701037.pdf, p.3) | `e358af0606d197c7` (2025032701037.pdf, p.3) | `c0947fd93dce9b9e` (2025032701037.pdf, p.26) |
| 15 | What were the beginning balance, current-year additions, and ending balance of BeiGene's gross unrecognized tax benefits for 2024? | `284b8f053d1c3163` (2025032701037.pdf, p.24) | `284b8f053d1c3163` (2025032701037.pdf, p.24) | `284b8f053d1c3163` (2025032701037.pdf, p.24) | `284b8f053d1c3163` (2025032701037.pdf, p.24) |
| 16 | How large is BeiGene's global clinical team and what operational advantage does it provide for clinical trials? | `de0f6a4b84536c25` (2025032701037.pdf, p.9) | `12420a5e97f3a266` (2025032701037.pdf, p.46) | `12420a5e97f3a266` (2025032701037.pdf, p.46) | `12420a5e97f3a266` (2025032701037.pdf, p.46) |
| 17 | How many In-Plant programs and installed vending units did MSC Industrial Supply have at the end of FY24? | `1f8f64922a5498dd` (MSC_General_Investor_Presentation_Fiscal_2024_Q4.pdf, p.1) | `6559cbe4050b5138` (MSC_General_Investor_Presentation_Fiscal_2024_Q4.pdf, p.18) | `6559cbe4050b5138` (MSC_General_Investor_Presentation_Fiscal_2024_Q4.pdf, p.18) | `6559cbe4050b5138` (MSC_General_Investor_Presentation_Fiscal_2024_Q4.pdf, p.18) |
| 18 | What annual cost savings did MSC's SKU consolidation achieve for the cleaner and degreaser products? | `f8bae049d72c4299` (MSC_General_Investor_Presentation_Fiscal_2024_Q4.pdf, p.9) | `f8bae049d72c4299` (MSC_General_Investor_Presentation_Fiscal_2024_Q4.pdf, p.9) | `f8bae049d72c4299` (MSC_General_Investor_Presentation_Fiscal_2024_Q4.pdf, p.9) | `f8bae049d72c4299` (MSC_General_Investor_Presentation_Fiscal_2024_Q4.pdf, p.9) |
| 19 | How large is the North American MRO market directly addressable by MSC and approximately how many distributors exist in the US? | `a90eacf921fdba04` (MSC_General_Investor_Presentation_Fiscal_2024_Q4.pdf, p.5) | `a90eacf921fdba04` (MSC_General_Investor_Presentation_Fiscal_2024_Q4.pdf, p.5) | `a90eacf921fdba04` (MSC_General_Investor_Presentation_Fiscal_2024_Q4.pdf, p.5) | `a90eacf921fdba04` (MSC_General_Investor_Presentation_Fiscal_2024_Q4.pdf, p.5) |
| 20 | Why does MSC management consider Free Cash Flow (FCF) useful, and what limitations of FCF do they note? | `8e57a9691577d941` (MSC_General_Investor_Presentation_Fiscal_2024_Q4.pdf, p.26) | `8e57a9691577d941` (MSC_General_Investor_Presentation_Fiscal_2024_Q4.pdf, p.26) | `8e57a9691577d941` (MSC_General_Investor_Presentation_Fiscal_2024_Q4.pdf, p.26) | `8e57a9691577d941` (MSC_General_Investor_Presentation_Fiscal_2024_Q4.pdf, p.26) |
| 21 | How are cash equivalents and investments managed and held for the City of El Paso Employees Retirement Trust according to Note 3? | `09666c0006e7328c` (2024-Annual-Comprehensive-Financial-Report.pdf, p.35) | `4031464dfd418ac7` (2024-Annual-Comprehensive-Financial-Report.pdf, p.38) | `09666c0006e7328c` (2024-Annual-Comprehensive-Financial-Report.pdf, p.35) | `09666c0006e7328c` (2024-Annual-Comprehensive-Financial-Report.pdf, p.35) |
| 22 | Which experience study period were the City of El Paso Employees Retirement Trust actuarial assumptions based on, and when were the new assumptions implemented? | `2925aca64174cbd4` (2024-Annual-Comprehensive-Financial-Report.pdf, p.98) | `2925aca64174cbd4` (2024-Annual-Comprehensive-Financial-Report.pdf, p.98) | `2925aca64174cbd4` (2024-Annual-Comprehensive-Financial-Report.pdf, p.98) | `2925aca64174cbd4` (2024-Annual-Comprehensive-Financial-Report.pdf, p.98) |
| 23 | How are internal controls evaluated and reviewed for the City of El Paso Employees Retirement Trust? | `6895f662a55f10c1` (2024-Annual-Comprehensive-Financial-Report.pdf, p.9) | `6895f662a55f10c1` (2024-Annual-Comprehensive-Financial-Report.pdf, p.9) | `6895f662a55f10c1` (2024-Annual-Comprehensive-Financial-Report.pdf, p.9) | `f6d8bcd91ebda44f` (2024-Annual-Comprehensive-Financial-Report.pdf, p.9) |
| 24 | In Note 4 of the El Paso ACFR, what were the August 31, 2023 fair values and hierarchy level of the Large Cap Index and Large Cap Dynamic bank collective investment funds? | `f02ea215710baabc` (2024-Annual-Comprehensive-Financial-Report.pdf, p.46) | `f02ea215710baabc` (2024-Annual-Comprehensive-Financial-Report.pdf, p.46) | `f02ea215710baabc` (2024-Annual-Comprehensive-Financial-Report.pdf, p.46) | `9d6ad44a6eb699a6` (2024-Annual-Comprehensive-Financial-Report.pdf, p.47) |
| 25 | What is the maximum share of a private equity pooled or fund-of-funds vehicle that CEPERT investments should represent under its investment guidelines? | `9eba0e6eb2041b06` (2024-Annual-Comprehensive-Financial-Report.pdf, p.87) | `9eba0e6eb2041b06` (2024-Annual-Comprehensive-Financial-Report.pdf, p.87) | `9eba0e6eb2041b06` (2024-Annual-Comprehensive-Financial-Report.pdf, p.87) | `9eba0e6eb2041b06` (2024-Annual-Comprehensive-Financial-Report.pdf, p.87) |
| 26 | How can a retiring member convert unused sick leave into service under Schedule B of the City of El Paso Employees Retirement Trust? | `861e1269f0e6bd2e` (2024-Annual-Comprehensive-Financial-Report.pdf, p.114) | `861e1269f0e6bd2e` (2024-Annual-Comprehensive-Financial-Report.pdf, p.114) | `861e1269f0e6bd2e` (2024-Annual-Comprehensive-Financial-Report.pdf, p.114) | `861e1269f0e6bd2e` (2024-Annual-Comprehensive-Financial-Report.pdf, p.114) |
| 27 | When and between which parties did the Rwanda Public Finance Management Reform Project originate, and what strategic plan did the credit support? | `ecde842f60491be7` (P1648071cc8a050af18c651fbf05a712e93.pdf, p.3) | `ecde842f60491be7` (P1648071cc8a050af18c651fbf05a712e93.pdf, p.3) | `ecde842f60491be7` (P1648071cc8a050af18c651fbf05a712e93.pdf, p.3) | `9ac57d608be2e632` (P1648071cc8a050af18c651fbf05a712e93.pdf, p.30) |
| 28 | What was management's comment in the Rwanda PFM Reform Project compliance audit report regarding monitoring implementation of audit recommendations? | `6536c6a2d3926c87` (P1648071cc8a050af18c651fbf05a712e93.pdf, p.27) | `72ed6acc918b4c3d` (P1648071cc8a050af18c651fbf05a712e93.pdf, p.45) | `6536c6a2d3926c87` (P1648071cc8a050af18c651fbf05a712e93.pdf, p.27) | `6536c6a2d3926c87` (P1648071cc8a050af18c651fbf05a712e93.pdf, p.27) |
| 29 | How are loans acquired directly by a public entity treated and how are inventories defined in the Rwanda PFM Reform Project audited financial statements? | `608f7d5d46240767` (P1648071cc8a050af18c651fbf05a712e93.pdf, p.15) | `608f7d5d46240767` (P1648071cc8a050af18c651fbf05a712e93.pdf, p.15) | `608f7d5d46240767` (P1648071cc8a050af18c651fbf05a712e93.pdf, p.15) | `608f7d5d46240767` (P1648071cc8a050af18c651fbf05a712e93.pdf, p.15) |
| 30 | Under which constitutional article and law does the Office of the Auditor General of Rwanda conduct the audit of the Public Finance Management Reform Project? | `929cf2b1ac47eb40` (P1648071cc8a050af18c651fbf05a712e93.pdf, p.36) | `6cde748986f74f24` (P1648071cc8a050af18c651fbf05a712e93.pdf, p.37) | `6cde748986f74f24` (P1648071cc8a050af18c651fbf05a712e93.pdf, p.37) | `6cde748986f74f24` (P1648071cc8a050af18c651fbf05a712e93.pdf, p.37) |
