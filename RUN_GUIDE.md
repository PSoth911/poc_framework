# Step-by-Step Guide: How to Use `poc_framework`

This guide walks you through everything in exact order—from placing your PDF dataset to running retrieval, evaluating all 4 methods, and reading your results.

---

## Which Script Do I Run?

**You only ever run `main.py`.**

You do **not** run the files inside `src/` directly. When you run `main.py`, it automatically runs the full pipeline in order:

```text
main.py
 ├── 1. src/ingestion.py        → Extracts text from PDFs → saves 1 JSON per PDF
 ├── 2. src/chunking.py         → Splits pages into chunks → saves chunks.json
 ├── 3. src/embedding.py        → Generates BGE-M3 embeddings → saves embeddings.npy
 ├── 4. src/dense_retrieval.py  → Builds FAISS index (Dense Retrieval)
 │      src/keyword_search.py   → Builds BM25 index (Keyword Retrieval)
 ├── 5. src/reranker.py         → Loads BGE Reranker v2-M3
 ├── 6. src/hybrid_retrieval.py → Runs Dense, BM25, Hybrid (RRF), and Reranked search
 └── 7. src/evaluation.py       → Computes Recall, Precision, MRR, NDCG & findings report
```

---

## Step 1: Activate the Environment (Every New Terminal)

Open PowerShell in `poc_framework/`:

```powershell
.\.venv\Scripts\Activate.ps1
```

### First-time installation only (skip if already installed)

If you are setting up on a new machine:

```powershell
# 1. Create and activate venv
py -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install PyTorch (CUDA version for NVIDIA GPU)
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128

# 3. Install all other dependencies
python -m pip install -r requirements.txt

# 4. Verify installation and GPU
python -c "import pymupdf, faiss, sentence_transformers, rank_bm25, psutil, torch; print('OK | CUDA:', torch.cuda.is_available())"
```

*(If you do not have an NVIDIA GPU, skip command #2 and just run `python -m pip install -r requirements.txt`.)*

---

## Step 2: Add Your PDF Dataset

Create a named folder inside `datasets/` with a `pdfs/` subfolder, and put your PDF files inside `pdfs/`:

```text
poc_framework/
└── datasets/
    └── my_dataset/
        └── pdfs/
            ├── report_1.pdf
            ├── report_2.pdf
            └── report_3.pdf
```

*(Example already in this repo: `datasets/finance_reports/pdfs/`.)*

---

## Step 3: First Run — Extract PDFs, Chunk & Embed

Run `main.py` pointing `--input` at your `pdfs` folder:

```powershell
py main.py --input datasets/my_dataset/pdfs
```

What this does:
1. Extracts text from every PDF and saves **one JSON per PDF** in `outputs/my_dataset/extracted/`.
2. Splits text into chunks and saves `outputs/my_dataset/chunks.json`.
3. Generates `BAAI/bge-m3` embeddings and saves `outputs/my_dataset/embeddings.npy`.

> **Note:** On the very first run, Hugging Face downloads `BAAI/bge-m3` and `BAAI/bge-reranker-v2-m3` automatically (requires internet). Subsequent runs reuse the cached models.

---

## Step 4: Test Your Own Queries (Fast Mode)

Once Step 3 has finished, use `--use-cache` so you do **not** have to re-extract or re-embed the PDFs:

```powershell
py main.py --input datasets/my_dataset/pdfs --use-cache --query "What was total revenue in 2024?"
```

You can pass multiple `--query` flags at once:

```powershell
py main.py --input datasets/my_dataset/pdfs --use-cache `
  --query "What was total revenue in 2024?" `
  --query "What were the key risk factors?"
```

Top results print in the terminal and are saved to `outputs/my_dataset/results/`.

---

## Step 5: Create `questions.json` for Evaluation

To measure **Recall@5, Recall@10, Precision@5, Precision@10, MRR, and NDCG**, create a file at:

```text
datasets/my_dataset/questions.json
```

How to fill it in:
1. Open `outputs/my_dataset/chunks.json` (generated in Step 3).
2. Find a chunk that answers a question you want to test, and copy its `"chunk_id"`.
3. Add it to `datasets/my_dataset/questions.json` using this format:

```json
{
    "dataset": "my_dataset",
    "questions": [
        {
            "id": "q01",
            "source_document": "report_1.pdf",
            "question": "What was total revenue in 2024?",
            "expected_answer": "Total revenue was $391,035 million.",
            "target_chunk_ids": [
                "6a2aa76fdfcf678c"
            ]
        }
    ]
}
```

> **Tip:** If multiple chunks in your PDFs contain the exact same correct answer (for example, both a Financial Highlights page and a Consolidated Income Statement page), list **all** of their `chunk_id`s inside `target_chunk_ids`.

---

## Step 6: Run Full 4-Method Benchmark & Evaluation

Now run with `--evaluate` (and `--use-cache` if you already embedded the PDFs in Step 3):

```powershell
py main.py --input datasets/my_dataset/pdfs --evaluate --use-cache
```

`main.py` will automatically detect `datasets/my_dataset/questions.json`, run all 4 methods (**Dense**, **BM25**, **Hybrid RRF**, **Hybrid + Reranker**), compute all metrics, and print the comparison summary in your terminal.

*(If your questions file is stored somewhere else, pass `--questions path/to/questions.json`.)*

---

## Step 7: Check Your Output Files

All outputs are saved under `outputs/<dataset_name>/`:

```text
outputs/my_dataset/
├── extracted/
│   ├── report_1.json                     # Extracted text pages for report_1.pdf
│   └── report_2.json                     # Extracted text pages for report_2.pdf
├── chunks.json                           # All text chunks with chunk_id & page numbers
├── embeddings.npy                        # BGE-M3 vectors (float32)
├── embedding_metadata.json               # Model name, batch size, vector shape
├── experiment_metadata.json              # Timing, config, RAM & GPU usage
└── results/
    ├── hybrid_retrieval_results.json     # Hybrid (RRF) results before reranking
    ├── reranked_results.json             # Final results after BGE Reranker
    ├── retrieval_comparison_results.json # Side-by-side Dense / BM25 / Hybrid / Reranked
    ├── evaluation_results.json           # Metrics breakdown for all 4 methods
    └── retrieval-findings.md             # Auto-generated Markdown summary report
```

Start by opening **`outputs/my_dataset/results/retrieval-findings.md`** to see the metric comparison table and per-question rankings.

---

## Useful Options & Cheat Sheet

| Goal | Command |
|---|---|
| First full run (extract + chunk + embed + evaluate) | `py main.py --input datasets/finance_reports/pdfs --evaluate` |
| Re-run evaluation fast without re-embedding | `py main.py --input datasets/finance_reports/pdfs --evaluate --use-cache` |
| Run with wider candidate pool (`top_k = 20`) | `py main.py --input datasets/finance_reports/pdfs --evaluate --use-cache --top-k 20` |
| Skip reranker (faster / lower VRAM) | `py main.py --input datasets/finance_reports/pdfs --evaluate --use-cache --skip-rerank` |
| Save results to a custom experiment folder | `py main.py --input datasets/finance_reports/pdfs --use-cache --output outputs/exp_topk20 --top-k 20` |
| Use a custom config file | `py main.py --input datasets/finance_reports/pdfs --config configs/default.json` |
| Run offline with cached models (avoids HF checks) | `$env:HF_HUB_OFFLINE="1"; py main.py --input datasets/finance_reports/pdfs --evaluate --use-cache` |

### Running Multiple Datasets Separately

If you have several dataset folders inside `datasets/` (each with its own `pdfs/` and `questions.json`):

```powershell
Get-ChildItem .\datasets -Directory | ForEach-Object {
    py main.py --input "$($_.FullName)\pdfs" --evaluate
}
```

### Configuration (`configs/default.json`)

You can adjust defaults in `configs/default.json`:

- `chunking.chunk_size` (`500`) / `chunk_overlap` (`100`) — word window size (if you change these, run **without** `--use-cache` so chunks and embeddings regenerate).
- `embedding.batch_size` (`16`) — lower to `8` if you ever hit GPU memory limits.
- `retrieval.top_k` (`10`, or `20` for wider candidate pooling) and `rrf_k` (`60`).
- `reranker.top_k` (`10`) — keep at least `10` when evaluating `@10` metrics.
- `evaluation.ks` (`[5, 10]`).

### Common Troubleshooting

- **`Dataset directory not found`**: Check your `--input` path matches where your PDFs actually live (e.g., `datasets/finance_reports/pdfs`).
- **`WARNING: No extractable text in <file>.pdf`**: That PDF is likely a scanned image without embedded text; OCR is not included in this baseline framework, so it is skipped automatically.
- **Changing PDFs or chunk size**: Always omit `--use-cache` after adding/removing PDFs or changing `chunk_size`/`chunk_overlap` so `chunks.json` and `embeddings.npy` rebuild cleanly.
