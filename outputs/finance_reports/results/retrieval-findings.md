# Financial RAG Retrieval PoC — Findings and Evaluation Report

## 1. Project Overview

### 1.1 Objective

The objective of this Proof of Concept (PoC) is to evaluate and compare multiple information retrieval strategies within the modular `poc_framework` pipeline for a financial and public-sector Retrieval-Augmented Generation (RAG) system.

The experiment compares four retrieval methods on the same corpus and question set:

1. BGE-M3 Dense Retrieval (FAISS `IndexFlatIP`)
2. BM25 Keyword Retrieval (`BM25Okapi`)
3. Hybrid Retrieval using Reciprocal Rank Fusion (RRF)
4. Hybrid Retrieval with BGE Reranker v2-M3

The evaluation examines retrieval accuracy (`Recall@K`, `Precision@K`), ranking quality (`MRR`, `NDCG@K`), execution latency, and RAM/GPU resource consumption on consumer laptop hardware.

### 1.2 Dataset

The input directory (`datasets/finance_reports/pdfs`) contained seven PDF documents spanning corporate financial reports, investor presentations, and public-sector financial audit reports. Six documents contained extractable text and were indexed; one document (`Annual-Audit-Report-2023-2024.pdf`) contained no embedded text layer (likely a scanned PDF requiring OCR) and was skipped during ingestion.

| Document | Extracted Pages | Chunks |
|---|---:|---:|
| `2024-Annual-Comprehensive-Financial-Report.pdf` (City of El Paso Employees Retirement Trust) | 135 | 142 |
| `2025032701037.pdf` (BeiGene FY2024 Annual Results Announcement) | 71 | 82 |
| `FY24_Q4_Consolidated_Financial_Statements.pdf` (Apple Inc. FY24 Q4 Statements) | 4 | 4 |
| `MSCI 2024 Annual Report.pdf` (MSCI Inc. 2024 Annual Report) | 126 | 197 |
| `MSC_General_Investor_Presentation_Fiscal_2024_Q4.pdf` (MSC Industrial Supply Co. FY24 Q4) | 35 | 37 |
| `P1648071cc8a050af18c651fbf05a712e93.pdf` (Rwanda OAG PFM Reform Project Audit FY2024) | 50 | 59 |
| `Annual-Audit-Report-2023-2024.pdf` *(skipped — no extractable text / scanned PDF)* | 0 | 0 |

| Dataset information | Value |
|---|---:|
| Input PDFs / Extracted PDFs | 7 / 6 |
| Total extracted pages | 421 |
| Total chunks | 521 |
| Text chunks | 521 |
| Configured chunk size | 500 words |
| Configured chunk overlap | 100 words |
| Observed average chunk length | 290.5 words (1,909.5 characters) |
| Benchmark questions | 12 |
| Answerable questions | 12 |

All 12 benchmark questions in `datasets/finance_reports/questions.json` (2 per extracted document) have manually verified expected answers and ground-truth `target_chunk_ids`. Each extracted PDF was also persisted individually under `outputs/finance_reports/extracted/<document_id>.json`.

### 1.3 Embedding Configuration

`BAAI/bge-m3` was used to generate normalized document and query embeddings in `float16` on GPU (stored as `float32` NumPy arrays for FAISS compatibility).

| Configuration | Value |
|---|---|
| Embedding model | `BAAI/bge-m3` |
| Inference precision (GPU) | `float16` |
| Embedding dimension | 1,024 |
| Normalization | L2-normalized (`normalize_embeddings: true`) |
| Batch size | 16 |
| Embedding file | `outputs/finance_reports/embeddings.npy` |
| Embedding shape | `(521, 1024)` |
| Stored data type | `float32` |

---

## 2. Retrieval Architecture

### 2.1 BGE-M3 Dense Retrieval

Dense retrieval encodes each chunk and query into a 1,024-dimensional L2-normalized vector using `BAAI/bge-m3`.

Because vectors are unit-normalized, inner product search via FAISS `IndexFlatIP` is mathematically equivalent to exact cosine similarity.

Configuration:
- Embedding model: `BAAI/bge-m3`
- Index: FAISS `IndexFlatIP` (exact inner product / cosine similarity)
- Retrieval depth: Top 10 candidates

### 2.2 BM25 Keyword Retrieval

BM25 is a lexical retrieval model implemented with `rank-bm25` (`BM25Okapi`).

Custom regex tokenization (`[a-zA-Z]+(?:['-][a-zA-Z]+)*|\d+(?:[.,]\d+)*%?`) preserves hyphenated words, decimal numbers, formatted financial figures, and percentages in lowercase form. Chunks with non-positive BM25 scores (`<= 0`) are filtered out.

BM25 excels when queries contain exact entity names, note numbers, financial line items, and domain-specific phrases (for example, `"Note 3"`, `"In-Plant"`, `"SKU consolidation"`, `"raw materials"`, or `"PFM"`).

### 2.3 Hybrid Retrieval — Reciprocal Rank Fusion

Hybrid retrieval fuses the ranked outputs of Dense Retrieval and BM25 using Reciprocal Rank Fusion (RRF).

For each question:
1. Dense Retrieval retrieves the top 10 candidates.
2. BM25 retrieves the top 10 candidates.
3. Reciprocal Rank Fusion combines both ranked lists.
4. RRF returns the top 10 fused candidates.

The RRF formula is:

$$
RRF(d) = \sum_{r \in R} \frac{1}{k + \text{rank}_r(d)}
$$

Where:
- $d$ is a document chunk.
- $R$ is the set of retrieval result lists (Dense and BM25).
- $\text{rank}_r(d)$ is the 1-based rank of chunk $d$ in list $r$.
- $k = 60$ is the smoothing constant.

### 2.4 BGE Reranker v2-M3

A cross-encoder reranker (`BAAI/bge-reranker-v2-m3`, loaded in `float16` on GPU) scores each `(query, chunk)` pair jointly rather than comparing independent vectors.

Pipeline:
1. Receive the top 10 candidates from Hybrid Retrieval.
2. Pair the question with each candidate chunk's text.
3. Compute cross-encoder relevance scores with `BAAI/bge-reranker-v2-m3`.
4. Sort candidates in descending order of reranker score.
5. Return the top 10 reranked candidates (preserving full depth so both `@5` and `@10` metrics can be calculated accurately).

**Note:** Cross-encoder reranker scores are relative ranking logits/scores and should not be interpreted as calibrated probabilities.

---

## 3. Evaluation Methodology

### 3.1 Evaluation Metrics

Four standard information retrieval metrics were calculated at cutoffs $K \in \{5, 10\}$:

**Recall@K**

Measures the fraction of relevant target chunks retrieved within the top $K$ results:

$$
\text{Recall@K} = \frac{|\text{Retrieved}_{1..K} \cap \text{Relevant}|}{|\text{Relevant}|}
$$

**Precision@K**

Measures the proportion of retrieved items in the top $K$ that are relevant (note: when a query has only 1 labeled target chunk, the theoretical maximum `Precision@5` is `0.2000` and maximum `Precision@10` is `0.1000`):

$$
\text{Precision@K} = \frac{|\text{Retrieved}_{1..K} \cap \text{Relevant}|}{K}
$$

**Mean Reciprocal Rank (MRR)**

Measures how highly the first relevant chunk is ranked across all $N$ queries:

$$
\text{MRR} = \frac{1}{N} \sum_{i=1}^{N} \frac{1}{\text{rank}_i}
$$

**Normalized Discounted Cumulative Gain (NDCG@K)**

Rewards placing relevant chunks closer to rank 1 using logarithmic position discounting:

$$
\text{DCG@K} = \sum_{r=1}^{K} \frac{\mathbb{I}(d_r \in \text{Relevant})}{\log_2(r + 1)}, \qquad \text{NDCG@K} = \frac{\text{DCG@K}}{\text{IDCG@K}}
$$

### 3.2 Evaluation Configuration

| Configuration | Value |
|---|---:|
| Total benchmark questions | 12 |
| Relevant expected chunk IDs | Manually verified (1–2 IDs per question) |
| Evaluation cutoffs ($K$) | 5 and 10 |
| Dense candidates for hybrid | 10 |
| BM25 candidates for hybrid | 10 |
| RRF constant ($k$) | 60 |
| RRF output candidates | 10 |
| Final reranked candidates | 10 |

The evaluation strictly measures whether the labeled `target_chunk_ids` are retrieved; it does not evaluate downstream LLM answer generation.

---

## 4. Retrieval Evaluation Results

### 4.1 Overall Comparison

Results obtained from `outputs/finance_reports/results/evaluation_results.json`:

| Retrieval method | Recall@5 | Precision@5 | NDCG@5 | Recall@10 | Precision@10 | NDCG@10 | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| BGE-M3 Dense | 0.6667 | 0.1500 | 0.6156 | 0.7500 | 0.0833 | 0.6407 | 0.6093 |
| BM25 | 0.8333 | 0.1833 | **0.7718** | **1.0000** | **0.1083** | **0.8312** | **0.7778** |
| Hybrid RRF | 0.8333 | 0.1833 | 0.7500 | 0.9167 | 0.1000 | 0.7778 | 0.7341 |
| Hybrid + BGE Reranker | **0.9167** | **0.2000** | 0.7609 | 0.9167 | 0.1000 | 0.7609 | 0.7083 |

### 4.2 Visual Comparison

**Recall@5**

| Method | Recall@5 |
|---|---:|
| BGE-M3 Dense | 66.7% |
| BM25 | 83.3% |
| Hybrid RRF | 83.3% |
| Hybrid + BGE Reranker | **91.7%** |

**MRR**

| Method | MRR |
|---|---:|
| BGE-M3 Dense | 0.6093 |
| BM25 | **0.7778** |
| Hybrid RRF | 0.7341 |
| Hybrid + BGE Reranker | 0.7083 |

### 4.3 Per-Question First Relevant Rank

| # | Document | Question (abbreviated) | Dense | BM25 | Hybrid | Reranked |
|---|---|---|---:|---:|---:|---:|
| Q1 | Apple FY24 Q4 | Total net sales and gross margin (12M FY24) | 1 | 1 | 1 | 1 |
| Q2 | Apple FY24 Q4 | Net income, D&A, and share-based comp on cash flow | 1 | 6 | 1 | 1 |
| Q3 | MSCI 2024 | Operating revenues, operating income, net income, diluted EPS | Miss | 6 | Miss | Miss |
| Q4 | MSCI 2024 | July 1, 2024 goodwill impairment test units & conclusion | 1 | 1 | 1 | 3 |
| Q5 | BeiGene FY24 | Net inventory breakdown as of Dec 31, 2024 | Miss | 1 | 3 | 2 |
| Q6 | BeiGene FY24 | Cash currency breakdown & accounts receivable growth | 1 | 1 | 1 | 1 |
| Q7 | MSC FY24 Q4 | In-Plant programs and installed vending units at FY24 end | 5 | 1 | 1 | 1 |
| Q8 | MSC FY24 Q4 | Annual cost savings from cleaner/degreaser SKU consolidation | 1 | 1 | 1 | 1 |
| Q9 | El Paso ACFR | Note 3 management and custody of cash & investments | 1 | 2 | 1 | 1 |
| Q10 | El Paso ACFR | Experience study period and actuarial assumption date | Miss | 2 | 7 | 3 |
| Q11 | Rwanda OAG | PFM Reform Project origin, parties, and strategic plan | 1 | 1 | 1 | 1 |
| Q12 | Rwanda OAG | Compliance audit management comment on recommendations | 9 | 1 | 3 | 3 |

### 4.4 Interpretation

**BGE-M3 Dense Retrieval**

Dense retrieval achieved Recall@5 of `0.6667`, Recall@10 of `0.7500`, and MRR of `0.6093`. It ranked the exact target chunk at Rank 1 for 7 of 12 questions, including Q2 (Apple cash flow, where BM25 dropped to Rank 6) and Q9 (El Paso Note 3, where BM25 was Rank 2). However, it missed 3 questions within the top 10 (Q3, Q5, Q10) where exact table labels or specific dates mattered.

**BM25 Keyword Retrieval**

Unlike corpora with short, heavily paraphrased queries, BM25 performed very strongly on this multi-organization corpus, achieving **1.0000 Recall@10**, **0.7778 MRR**, and **0.8312 NDCG@10**. Because the 6 PDFs come from distinct entities (Apple, MSCI, BeiGene, MSC Industrial Supply, El Paso Retirement Trust, Rwanda OAG) and the custom tokenizer preserves financial numbers and domain terms, lexical signals strongly narrowed candidates to the exact right document and section.

**Hybrid RRF**

Hybrid RRF improved substantially over Dense alone:
- Recall@5 increased from `0.6667` to `0.8333` (+16.7 percentage points).
- Recall@10 increased from `0.7500` to `0.9167` (+16.7 percentage points).
- MRR increased from `0.6093` to `0.7341` (+0.1248).

On Q2 and Q9, Hybrid preserved Dense's Rank 1 result where BM25 ranked lower; on Q5, Q7, Q10, and Q12, Hybrid recovered relevant chunks that Dense missed or ranked low. However, because `top_k` was set to 10 for fusion, Q3 (ranked 6th by BM25 and missed by Dense) fell just outside the top 10 fused candidates.

**Hybrid + BGE Reranker v2-M3**

Adding `BAAI/bge-reranker-v2-m3` achieved the **highest Recall@5 (`0.9167`)** and **highest Precision@5 (`0.2000`)** across all methods — placing the target chunk inside the top 5 for **11 of 12 questions**.
- On Q5 (BeiGene inventories), reranking promoted the target from Rank 3 to Rank 2.
- On Q10 (El Paso actuarial assumptions), reranking promoted the target from Rank 7 to Rank 3 (moving a miss@5 into a hit@5).
- On Q4 (MSCI goodwill impairment), however, reranking demoted the target from Rank 1 to Rank 3 in favor of another goodwill sensitivity paragraph (`p.57`), which lowered overall MRR slightly (`0.7083` vs Hybrid's `0.7341`).
- Because the reranker only receives the 10 candidates passed from Hybrid RRF, it cannot recover Q3 once Hybrid drops it.

---

## 5. Resource and Performance Evaluation

A dedicated stage-by-stage benchmark was executed on the full 6-document (521-chunk, 12-question) pipeline in offline cached-model mode (`HF_HUB_OFFLINE=1`) using `float16` precision on the GPU.

### 5.1 Hardware & Software Environment

| Component | Specification |
|---|---|
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU (6,141 MB VRAM) |
| Python / PyTorch | Python 3.13.14 / PyTorch `2.11.0+cu128` (CUDA enabled) |
| Libraries | `sentence-transformers 6.3.0`, `faiss-cpu 1.16.1`, `pymupdf 2.2`, `rank-bm25 0.2.2` |

### 5.2 Per-Stage Execution Time and Memory Profile

| Pipeline Stage | Execution Time | Process RAM After Stage | GPU Allocated After Stage |
|---|---:|---:|---:|
| Startup (imports loaded) | — | 700.71 MB | 0.00 MB |
| Document ingestion (7 scanned / 6 extracted, 421 pages) | 0.77 s | 720.00 MB | 0.00 MB |
| Chunking (521 chunks) | 0.02 s | 720.63 MB | 0.00 MB |
| Embedding generation (`BAAI/bge-m3`, fp16, batch 16) | 15.52 s | 2,813.14 MB | 1,092.16 MB |
| Index building (FAISS `IndexFlatIP` + `BM25Okapi`) | 0.05 s | 2,819.64 MB | 1,092.16 MB |
| Dense retrieval (12 queries) | 0.21 s *(17.3 ms/q)* | — | 1,092.16 MB |
| BM25 retrieval (12 queries) | 0.02 s *(1.7 ms/q)* | — | 1,092.16 MB |
| Hybrid RRF retrieval (12 queries) | 0.21 s *(17.4 ms/q)* | 2,842.57 MB | 1,092.16 MB |
| Reranker loading (`BAAI/bge-reranker-v2-m3`, fp16) | 4.96 s | 3,226.97 MB | 2,175.23 MB |
| Reranking (12 queries × 10 candidates = 120 pairs) | 3.40 s *(283.3 ms/q)* | 3,249.68 MB | 2,175.23 MB |

| Peak Resource Summary | Value |
|---|---:|
| Peak GPU allocated during embedding | 1,458.85 MB |
| Peak GPU allocated end-to-end (both models resident, fp16) | 2,388.78 MB |
| Peak sampled process RAM (50 ms sampling interval) | 4,343.63 MB |
| End-to-end active pipeline time (offline cached models) | ~25.2 s |

### 5.3 Precision Impact (`float32` vs `float16` on 6 GB VRAM)

An earlier baseline run loaded both `BAAI/bge-m3` and `BAAI/bge-reranker-v2-m3` in default `float32`, consuming **4,341.01 MB** allocated and **5,966.00 MB** reserved VRAM — leaving less than 175 MB headroom on the 6 GB RTX 4050. Switching both models to `float16` on CUDA reduced steady-state GPU allocation by **50%** (to **2,175.23 MB** allocated, **2,388.78 MB** peak allocated, **3,006.00 MB** reserved), making co-resident embedding + reranking safe and fast on 6 GB consumer GPUs.

### 5.4 Retrieval vs. Reranking Latency Comparison

| Resource | Hybrid Retrieval (12 queries) | BGE Reranker (12 queries, 120 pairs) |
|---|---:|---:|
| Query-stage execution time | 0.21 s | 3.40 s |
| Average latency per query | 17.4 ms | 283.3 ms |
| Incremental model GPU footprint (fp16) | 1,092.16 MB (`bge-m3`) | +1,083.07 MB (`bge-reranker-v2-m3`) |
| Steady-state RAM after stage | 2,842.57 MB | 3,249.68 MB |

On GPU, hybrid retrieval is effectively instantaneous (~17 ms/query), while cross-encoder reranking accounts for ~94% of per-query latency (~283 ms/query for 10 candidates) — still well within interactive latency budgets.

---

## 6. Limitations

Several limitations should be considered when interpreting these results:

### 6.1 Small Benchmark Size

The evaluation set contains 12 questions (2 per extracted document). While it covers all 6 readable documents, a larger benchmark (50–100+ queries including multi-hop, paraphrased, and cross-document questions) is needed for statistically robust conclusions.

### 6.2 Strict Single-Chunk Ground Truth Dependency (Q3 Case Study)

Strict `chunk_id` matching penalizes valid alternate evidence chunks that contain the exact same financial figures.

For example, on **Q3** (*"What were MSCI's operating revenues, operating income, net income, and diluted EPS in 2024?"*):
- The labeled target chunk was `d83b51aaf54ae483` (`MSCI 2024 Annual Report.pdf`, p. 3 — *Financial Highlights*).
- Both **Hybrid RRF** and **Hybrid + Reranker** returned `66fe1516454cb423` (`MSCI 2024 Annual Report.pdf`, p. 81 — *MSCI Inc. Consolidated Statements of Income*) at **Rank 1**, which directly reports the exact audited 2024 operating revenues, operating income, net income, and diluted EPS.
- Dense Retrieval returned `28ed17a7c152c708` (p. 4 — *Selected Quarterly Financial Data*, containing FY2024 totals) at **Rank 1**.

Because only p. 3 was labeled in `target_chunk_ids`, strict ID matching scored Dense, Hybrid, and Reranked as a **Miss** on Q3 even though they surfaced the primary audited income statement at Rank 1. Counting p. 81 as valid evidence would bring Hybrid + Reranker to **100% Recall@5 (12/12)** and substantially increase MRR.

### 6.3 Scanned PDFs Without OCR

`Annual-Audit-Report-2023-2024.pdf` (7.2 MB) contained no extractable text layer and was skipped by PyMuPDF. Supporting scanned audit and financial documents requires an OCR fallback (such as PaddleOCR, Tesseract, or vision-based PDF parsing).

### 6.4 Narrow Hybrid Candidate Pool (`top_k = 10`)

Both Dense and BM25 retrieved only 10 candidates each for RRF fusion, and only 10 fused candidates were passed to the reranker. Increasing the first-stage retrieval pool (e.g., `top_k = 20` or `30` before reranking down to `top_k = 5` or `10`) reduces the risk of dropping relevant chunks before the cross-encoder sees them.

### 6.5 Table-Aware Chunking Not Implemented

All 521 chunks were created with fixed word-window splitting (`500` words, `100` overlap) without dedicated table extraction. Financial tables can lose row/column alignment across page or chunk boundaries.

### 6.6 End-to-End Generation Not Evaluated

This benchmark evaluates retrieval only. It does not measure LLM answer faithfulness, numerical accuracy, citation quality, or hallucination rate.

---

## 7. Recommendations and Future Improvements

1. **Widen the first-stage candidate pool before reranking:** Retrieve `top_k = 20`–`30` from Dense and BM25 into RRF, then pass the top 20 candidates to `BAAI/bge-reranker-v2-m3` so the cross-encoder can rescue items ranked 11–20.
2. **Support multi-evidence ground truth:** Audit `questions.json` to include all chunks that validly answer each question (e.g., adding MSCI p. 81 Consolidated Statements of Income alongside p. 3 Financial Highlights for Q3) and expand to 30–50+ queries including paraphrased questions without exact entity keywords.
3. **Add OCR fallback for scanned PDFs:** Integrate an OCR pass for pages where PyMuPDF returns empty text so `Annual-Audit-Report-2023-2024.pdf` is indexed.
4. **Add table-aware extraction/chunking:** Extract financial tables as structured Markdown or dedicated table chunks to improve dense retrieval on tabular queries (such as Q5 BeiGene inventories).
5. **Tune RRF weights or alpha blending:** Evaluate weighted RRF or learned score fusion when BM25 and Dense have asymmetric accuracy on a corpus.
6. **Add end-to-end RAG answer evaluation:** Pair the top-5 reranked chunks with an LLM judge or RAGAS-style faithfulness/answer-relevancy metrics.

---

## 8. Final Conclusion

This PoC benchmarked four retrieval methods (`BGE-M3 Dense`, `BM25`, `Hybrid RRF`, and `Hybrid + BGE Reranker v2-M3`) across 6 extracted financial and public-sector PDFs (421 pages, 521 chunks) and 12 verified benchmark questions using the updated `poc_framework`.

- **Hybrid + BGE Reranker v2-M3** achieved the highest top-5 retrieval accuracy (**Recall@5 = 0.9167**, **Precision@5 = 0.2000**), beating Dense Retrieval by **+25.0 percentage points** in Recall@5 (`0.6667` → `0.9167`) and improving Hybrid RRF by **+8.3 percentage points** (`0.8333` → `0.9167`).
- **BM25** achieved the highest **MRR (`0.7778`)** and **Recall@10 (`1.0000`)** on strict single-ID matching, largely because the corpus spans six distinct organizations with strong lexical signatures and because Hybrid/Reranked surfaced an unlabeled duplicate evidence chunk (MSCI p. 81 Consolidated Statements of Income) at Rank 1 on Q3.
- **GPU efficiency:** Loading `BAAI/bge-m3` and `BAAI/bge-reranker-v2-m3` in `float16` cut VRAM consumption in half (~**2.33 GB peak allocated** vs ~5.97 GB reserved in `float32`), enabling end-to-end ingestion, embedding, hybrid indexing, and reranking in **~25.2 seconds** on an RTX 4050 Laptop GPU, with interactive query latency of **17.4 ms/query** for Hybrid RRF and **283.3 ms/query** for cross-encoder reranking.

**Final finding:** **Hybrid Retrieval + BGE Reranker v2-M3** delivered the strongest top-5 retrieval coverage (`91.7%` Recall@5) while running comfortably within a 6 GB laptop GPU budget in `float16`. Expanding the first-stage candidate pool (`top_k = 20` before reranking), labeling all equivalent evidence chunks, and testing on a larger paraphrased question set are recommended as the next steps before production selection.
