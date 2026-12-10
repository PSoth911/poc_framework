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
| Execution Time | 170.76s |
| Process RAM | 3117.88 MB (System 88.0%) |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU (Allocated: 2175.23 MB, Reserved: 3006.0 MB) |

## 2. Evaluation Metrics Comparison

Evaluated on **12** questions.

| Method | recall@5 | precision@5 | ndcg@5 | recall@10 | precision@10 | ndcg@10 | mrr |
|---|---|---|---|---|---|---|---|
| `dense` | 0.6667 | 0.1500 | 0.6156 | 0.7500 | 0.0833 | 0.6407 | 0.6093 |
| `bm25` | 0.8333 | 0.1833 | 0.7718 | 1.0000 | 0.1083 | 0.8312 | 0.7778 |
| `hybrid` | 0.8333 | 0.1833 | 0.7500 | 0.9167 | 0.1000 | 0.7778 | 0.7341 |
| `reranked` | 0.9167 | 0.2000 | 0.7609 | 0.9167 | 0.1000 | 0.7609 | 0.7083 |

**Highest MRR:** `bm25` (0.7778)

### First Relevant Chunk Rank by Question

| # | Question | `dense` | `bm25` | `hybrid` | `reranked` |
|---|---|---|---|---|---|
| 1 | What were Apple's total net sales and gross margin for the twelve months ended September 28, 2024? | 1 | 1 | 1 | 1 |
| 2 | What were Apple's net income, depreciation and amortization, and share-based compensation expense on the FY24 cash flow statement? | 1 | 6 | 1 | 1 |
| 3 | What were MSCI's operating revenues, operating income, net income, and diluted EPS in 2024? | Miss | 6 | Miss | Miss |
| 4 | Which reporting units were included in MSCI's July 1, 2024 annual goodwill impairment test and what was the conclusion? | 1 | 1 | 1 | 3 |
| 5 | What was BeiGene's net inventory breakdown (raw materials, work in process, and finished goods) as of December 31, 2024? | Miss | 1 | 3 | 2 |
| 6 | How was BeiGene's cash, cash equivalents and restricted cash broken down by currency as of December 31, 2024, and by how much did accounts receivable increase? | 1 | 1 | 1 | 1 |
| 7 | How many In-Plant programs and installed vending units did MSC Industrial Supply have at the end of FY24? | 5 | 1 | 1 | 1 |
| 8 | What annual cost savings did MSC's SKU consolidation achieve for the cleaner and degreaser products? | 1 | 1 | 1 | 1 |
| 9 | How are cash equivalents and investments managed and held for the City of El Paso Employees Retirement Trust according to Note 3? | 1 | 2 | 1 | 1 |
| 10 | Which experience study period were the City of El Paso Employees Retirement Trust actuarial assumptions based on, and when were the new assumptions implemented? | Miss | 2 | 7 | 3 |
| 11 | When and between which parties did the Rwanda Public Finance Management Reform Project originate, and what strategic plan did the credit support? | 1 | 1 | 1 | 1 |
| 12 | What was management's comment in the Rwanda PFM Reform Project compliance audit report regarding monitoring implementation of audit recommendations? | 9 | 1 | 3 | 3 |

## 3. Sample Top-1 Retrieval Comparison

| # | Query | Dense Top-1 | BM25 Top-1 | Hybrid Top-1 | Reranked Top-1 |
|---|---|---|---|---|---|
| 1 | What were Apple's total net sales and gross margin for the twelve months ended September 28, 2024? | `6a2aa76fdfcf678c` (FY24_Q4_Consolidated_Financial_Statements.pdf, p.1) | `6a2aa76fdfcf678c` (FY24_Q4_Consolidated_Financial_Statements.pdf, p.1) | `6a2aa76fdfcf678c` (FY24_Q4_Consolidated_Financial_Statements.pdf, p.1) | `6a2aa76fdfcf678c` (FY24_Q4_Consolidated_Financial_Statements.pdf, p.1) |
| 2 | What were Apple's net income, depreciation and amortization, and share-based compensation expense on the FY24 cash flow statement? | `983de93fb30e4dfb` (FY24_Q4_Consolidated_Financial_Statements.pdf, p.3) | `bb164934b5af18bb` (MSC_General_Investor_Presentation_Fiscal_2024_Q4.pdf, p.17) | `983de93fb30e4dfb` (FY24_Q4_Consolidated_Financial_Statements.pdf, p.3) | `983de93fb30e4dfb` (FY24_Q4_Consolidated_Financial_Statements.pdf, p.3) |
| 3 | What were MSCI's operating revenues, operating income, net income, and diluted EPS in 2024? | `28ed17a7c152c708` (MSCI 2024 Annual Report.pdf, p.4) | `87b8035956b680fd` (MSCI 2024 Annual Report.pdf, p.92) | `66fe1516454cb423` (MSCI 2024 Annual Report.pdf, p.81) | `66fe1516454cb423` (MSCI 2024 Annual Report.pdf, p.81) |
| 4 | Which reporting units were included in MSCI's July 1, 2024 annual goodwill impairment test and what was the conclusion? | `21fbff1ab0d063e5` (MSCI 2024 Annual Report.pdf, p.88) | `21fbff1ab0d063e5` (MSCI 2024 Annual Report.pdf, p.88) | `21fbff1ab0d063e5` (MSCI 2024 Annual Report.pdf, p.88) | `e782fe439cd6ea3b` (MSCI 2024 Annual Report.pdf, p.57) |
| 5 | What was BeiGene's net inventory breakdown (raw materials, work in process, and finished goods) as of December 31, 2024? | `e1efd7785e6d7987` (2025032701037.pdf, p.1) | `1ccaa17248233db7` (2025032701037.pdf, p.18) | `a2bace1e40bdc30d` (2025032701037.pdf, p.15) | `de0f6a4b84536c25` (2025032701037.pdf, p.9) |
| 6 | How was BeiGene's cash, cash equivalents and restricted cash broken down by currency as of December 31, 2024, and by how much did accounts receivable increase? | `ef115d2ee45facec` (2025032701037.pdf, p.55) | `ef115d2ee45facec` (2025032701037.pdf, p.55) | `ef115d2ee45facec` (2025032701037.pdf, p.55) | `ef115d2ee45facec` (2025032701037.pdf, p.55) |
| 7 | How many In-Plant programs and installed vending units did MSC Industrial Supply have at the end of FY24? | `1f8f64922a5498dd` (MSC_General_Investor_Presentation_Fiscal_2024_Q4.pdf, p.1) | `6559cbe4050b5138` (MSC_General_Investor_Presentation_Fiscal_2024_Q4.pdf, p.18) | `6559cbe4050b5138` (MSC_General_Investor_Presentation_Fiscal_2024_Q4.pdf, p.18) | `6559cbe4050b5138` (MSC_General_Investor_Presentation_Fiscal_2024_Q4.pdf, p.18) |
| 8 | What annual cost savings did MSC's SKU consolidation achieve for the cleaner and degreaser products? | `f8bae049d72c4299` (MSC_General_Investor_Presentation_Fiscal_2024_Q4.pdf, p.9) | `f8bae049d72c4299` (MSC_General_Investor_Presentation_Fiscal_2024_Q4.pdf, p.9) | `f8bae049d72c4299` (MSC_General_Investor_Presentation_Fiscal_2024_Q4.pdf, p.9) | `f8bae049d72c4299` (MSC_General_Investor_Presentation_Fiscal_2024_Q4.pdf, p.9) |
| 9 | How are cash equivalents and investments managed and held for the City of El Paso Employees Retirement Trust according to Note 3? | `09666c0006e7328c` (2024-Annual-Comprehensive-Financial-Report.pdf, p.35) | `4031464dfd418ac7` (2024-Annual-Comprehensive-Financial-Report.pdf, p.38) | `09666c0006e7328c` (2024-Annual-Comprehensive-Financial-Report.pdf, p.35) | `09666c0006e7328c` (2024-Annual-Comprehensive-Financial-Report.pdf, p.35) |
| 10 | Which experience study period were the City of El Paso Employees Retirement Trust actuarial assumptions based on, and when were the new assumptions implemented? | `2925aca64174cbd4` (2024-Annual-Comprehensive-Financial-Report.pdf, p.98) | `2925aca64174cbd4` (2024-Annual-Comprehensive-Financial-Report.pdf, p.98) | `2925aca64174cbd4` (2024-Annual-Comprehensive-Financial-Report.pdf, p.98) | `2925aca64174cbd4` (2024-Annual-Comprehensive-Financial-Report.pdf, p.98) |
| 11 | When and between which parties did the Rwanda Public Finance Management Reform Project originate, and what strategic plan did the credit support? | `ecde842f60491be7` (P1648071cc8a050af18c651fbf05a712e93.pdf, p.3) | `ecde842f60491be7` (P1648071cc8a050af18c651fbf05a712e93.pdf, p.3) | `ecde842f60491be7` (P1648071cc8a050af18c651fbf05a712e93.pdf, p.3) | `9ac57d608be2e632` (P1648071cc8a050af18c651fbf05a712e93.pdf, p.30) |
| 12 | What was management's comment in the Rwanda PFM Reform Project compliance audit report regarding monitoring implementation of audit recommendations? | `6536c6a2d3926c87` (P1648071cc8a050af18c651fbf05a712e93.pdf, p.27) | `72ed6acc918b4c3d` (P1648071cc8a050af18c651fbf05a712e93.pdf, p.45) | `6536c6a2d3926c87` (P1648071cc8a050af18c651fbf05a712e93.pdf, p.27) | `6536c6a2d3926c87` (P1648071cc8a050af18c651fbf05a712e93.pdf, p.27) |
