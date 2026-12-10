# How to Run the Complete RAG Retrieval Framework

This guide explains how to install dependencies, prepare a dataset, configure the framework, and run the complete RAG retrieval pipeline.

## 1. Project Structure

Make sure your project has the following structure:

```text
poc_framework/
├── datasets/
├── configs/
│   └── default.json
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── ingestion.py
│   ├── chunking.py
│   ├── embedding.py
│   ├── dense_retrieval.py
│   ├── keyword_search.py
│   ├── hybrid_retrieval.py
│   ├── reranker.py
│   ├── evaluation.py
│   └── resource_monitor.py
├── outputs/
├── main.py
├── requirements.txt
└── .gitignore
```

## 2. Activate Your Python Environment

Open your terminal in the `poc_framework` directory.

Activate your virtual environment:

**Windows PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
```

If you use a different environment name, replace `.venv` accordingly.

## 3. Install Dependencies

Install the required packages:

```powershell
py -m pip install -r requirements.txt
```

Verify the important packages:

```powershell
py -c "import fitz, faiss, sentence_transformers, rank_bm25, psutil; print('All imports successful')"
```

> **Note:** If you already have a CUDA-enabled PyTorch installation, check your PyTorch version and CUDA availability before reinstalling or changing PyTorch.

```powershell
py -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

## 4. Prepare Your Dataset

Create a folder for each dataset inside `datasets/`.

For example:

```text
poc_framework/
└── datasets/
    ├── finance_reports/
    │   └── pdfs/
    │       ├── apple_2024.pdf
    │       ├── microsoft_2024.pdf
    │       └── nvidia_2024.pdf
    │
    └── capstone_reports/
        └── pdfs/
            ├── report_1.pdf
            ├── report_2.pdf
            └── report_3.pdf
```

Place your PDF files inside the corresponding `pdfs` directory.

The framework processes PDFs recursively from the input directory.

## 5. Configure the Framework

Open:

```text
configs/default.json
```

Example configuration:

```json
{
    "ingestion": {
        "supported_extensions": [".pdf"]
    },
    "chunking": {
        "chunk_size": 500,
        "chunk_overlap": 100
    },
    "embedding": {
        "model_name": "BAAI/bge-m3",
        "batch_size": 16,
        "normalize_embeddings": true
    },
    "retrieval": {
        "top_k": 10,
        "rrf_k": 60
    },
    "reranker": {
        "model_name": "BAAI/bge-reranker-v2-m3",
        "top_k": 10
    },
    "evaluation": {
        "metrics": ["recall", "precision", "mrr", "ndcg"],
        "ks": [5, 10]
    }
}
```

### Configuration Explanation

| Parameter | Description |
|---|---|
| `chunk_size` | Maximum number of words in each chunk |
| `chunk_overlap` | Number of overlapping words between chunks |
| `model_name` | Embedding model used to convert text into vectors |
| `batch_size` | Number of chunks processed per embedding batch |
| `normalize_embeddings` | Normalizes embedding vectors |
| `top_k` | Number of candidates retrieved |
| `rrf_k` | Constant used in Reciprocal Rank Fusion |
| `reranker.model_name` | Cross-encoder model used to rerank candidates |
| `reranker.top_k` | Number of results retained after reranking |
| `evaluation.ks` | Values of K used to calculate retrieval metrics |

**Important:** Keep the reranker output at 10 when evaluating Recall@5 and Recall@10. Otherwise, Recall@10 cannot be calculated correctly from a list containing only five results.

## 6. Run the Complete Framework

### Step 1: Check Python Syntax

```powershell
py -m compileall main.py src
```

### Step 2: Check Available Arguments

```powershell
py main.py --help
```

### Step 3: Run the Complete Pipeline

For the finance dataset:

```powershell
py main.py --input datasets/finance_reports/pdfs
```

The framework will automatically:

1. Ingest PDF documents.
2. Extract text from each page.
3. Split extracted text into chunks.
4. Generate embeddings using BGE-M3.
5. Build the dense retrieval index.
6. Build the BM25 keyword retrieval index.
7. Perform hybrid retrieval using Reciprocal Rank Fusion.
8. Rerank retrieved candidates using BGE Reranker.
9. Save experiment results and metadata.

### Step 4: Run a Specific Query

```powershell
py main.py --input datasets/finance_reports/pdfs --query "What was Apple's total revenue in 2024?"
```

You can provide multiple queries:

```powershell
py main.py --input datasets/finance_reports/pdfs --query "What was Apple's total revenue in 2024?" --query "What was Microsoft's operating income in 2024?"
```

### Step 5: Override Configuration Values

You can override some configuration values directly from the command line.

For example:

```powershell
py main.py --input datasets/finance_reports/pdfs --top-k 20 --rrf-k 60
```

Skip reranking:

```powershell
py main.py --input datasets/finance_reports/pdfs --skip-rerank
```

Specify a custom output directory:

```powershell
py main.py --input datasets/finance_reports/pdfs --output outputs/finance_experiment_01
```

Use a different configuration file:

```powershell
py main.py --input datasets/finance_reports/pdfs --config configs/finance.json
```

## 7. Run Evaluation

Evaluation requires a question file containing ground-truth relevant chunk IDs.

Example question file:

```json
{
    "questions": [
        {
            "question": "What was Apple's total revenue in 2024?",
            "target_chunk_ids": [
                "your_relevant_chunk_id"
            ]
        }
    ]
}
```

Run evaluation:

```powershell
py main.py --input datasets/finance_reports/pdfs --questions datasets/finance_reports/questions.json --evaluate
```

The framework calculates:

- **Recall@K:** How many relevant chunks were retrieved.
- **Precision@K:** How many retrieved chunks were relevant.
- **MRR:** How highly the first relevant result was ranked.
- **NDCG@K:** How well relevant results were ranked, considering their positions.

> **Important:** Replace the example chunk ID with actual relevant chunk IDs from your dataset. Questions and expected answers alone are not sufficient to calculate these retrieval metrics reliably.

## 8. Understand the Output

After running the framework, results are saved inside `outputs/<dataset_name>/`.

Example:

```text
outputs/
└── finance_reports/
    ├── extracted/
    │   ├── <document_1>.json
    │   └── <document_2>.json
    ├── chunks.json
    ├── embeddings.npy
    ├── embedding_metadata.json
    ├── experiment_metadata.json
    └── results/
        ├── hybrid_retrieval_results.json
        ├── reranked_results.json
        ├── retrieval_comparison_results.json
        ├── evaluation_results.json
        └── retrieval-findings.md
```

| Output file | Description |
|---|---|
| `extracted/<doc>.json` | Extracted text pages saved as one JSON file per PDF |
| `chunks.json` | Text chunks and their metadata |
| `embeddings.npy` | Generated embedding vectors |
| `embedding_metadata.json` | Embedding model name, batch size, shape, and dtype |
| `experiment_metadata.json` | Experiment configuration, execution time, and resource usage |
| `results/hybrid_retrieval_results.json` | Hybrid (RRF) retrieval results before reranking |
| `results/reranked_results.json` | Final reranked results after cross-encoder reranking |
| `results/retrieval_comparison_results.json` | Side-by-side Dense, BM25, Hybrid, and Reranked results per query |
| `results/evaluation_results.json` | Multi-method retrieval evaluation metrics (`Recall@K`, `Precision@K`, `MRR`, `NDCG@K`) |
| `results/retrieval-findings.md` | Auto-generated Markdown summary table and findings report |

> **Tip:** Pass `--use-cache` on subsequent runs to reuse existing `chunks.json` and `embeddings.npy` without re-extracting or re-embedding the PDFs.

## 9. Recommended Experiment Workflow

To compare retrieval strategies fairly, use the same dataset, questions, and relevance judgments across experiments.

| Experiment | Retrieval Method | Reranking |
|---|---|---|
| Experiment 1 | Dense Retrieval | Disabled |
| Experiment 2 | BM25 | Disabled |
| Experiment 3 | Hybrid Retrieval (RRF) | Disabled |
| Experiment 4 | Hybrid Retrieval (RRF) | BGE Reranker |

Compare the results using:

- Recall@5 and Recall@10
- Precision@5 and Precision@10
- MRR
- NDCG@5 and NDCG@10
- Execution time
- RAM and GPU memory usage

**Note:** The current `main.py` implements the hybrid retrieval pipeline, with optional reranking. Dense-only and BM25-only experiments require separate execution paths or small extensions to the orchestrator.

## 10. Current Framework Limitations

The current implementation is a baseline framework. It does not yet include:

- Persistent embedding and index caching.
- OCR for scanned PDFs.
- DOCX and XLSX ingestion.
- Independent command-line execution for every module.
- Peak resource monitoring over the entire pipeline.
- Separate evaluation reports for hybrid retrieval before and after reranking.

These can be added as future improvements.