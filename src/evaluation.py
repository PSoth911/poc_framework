import json
import math
from pathlib import Path


def recall_at_k(retrieved_ids, relevant_ids, k):
    relevant = set(relevant_ids)

    if not relevant:
        return 0.0

    retrieved = set(retrieved_ids[:k])

    return len(retrieved & relevant) / len(relevant)


def precision_at_k(retrieved_ids, relevant_ids, k):
    relevant = set(relevant_ids)

    if k <= 0:
        return 0.0

    retrieved = retrieved_ids[:k]

    if not retrieved:
        return 0.0

    hits = sum(
        1 for chunk_id in retrieved
        if chunk_id in relevant
    )

    return hits / k


def reciprocal_rank(retrieved_ids, relevant_ids):
    relevant = set(relevant_ids)

    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant:
            return 1.0 / rank

    return 0.0


def ndcg_at_k(retrieved_ids, relevant_ids, k):
    relevant = set(relevant_ids)

    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, chunk_id in enumerate(
            retrieved_ids[:k], start=1
        )
        if chunk_id in relevant
    )

    ideal_hits = min(len(relevant), k)

    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )

    return dcg / idcg if idcg else 0.0


def load_questions(questions_path):
    questions_path = Path(questions_path)

    if not questions_path.exists():
        raise FileNotFoundError(
            f"Questions file not found: {questions_path}"
        )

    with questions_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    questions = (
        data["questions"]
        if isinstance(data, dict) and "questions" in data
        else data
    )

    if not isinstance(questions, list) or not questions:
        raise ValueError("No evaluation questions found.")

    return questions


def _evaluate_predictions(questions, retrieved_by_query, ks=(5, 10)):
    results = []
    metric_totals = {
        f"{metric}@{k}": 0.0
        for k in ks
        for metric in ("recall", "precision", "ndcg")
    }
    metric_totals["mrr"] = 0.0

    evaluated = 0

    for item in questions:
        query = item.get("question") or item.get("query")

        relevant_ids = (
            item.get("target_chunk_ids")
            or item.get("relevant_chunk_ids")
            or item.get("relevant_ids")
        )

        if not query:
            raise ValueError(
                f"Missing question/query: {item}"
            )

        if not relevant_ids:
            raise ValueError(
                f"Missing relevance labels for question: {query}"
            )

        retrieved = retrieved_by_query[query]
        retrieved_ids = [
            result["chunk_id"]
            for result in retrieved
        ]

        evaluated += 1

        first_hit_rank = next(
            (
                rank
                for rank, cid in enumerate(retrieved_ids, start=1)
                if cid in set(relevant_ids)
            ),
            None
        )

        question_metrics = {
            "query": query,
            "retrieved_chunk_ids": retrieved_ids,
            "relevant_chunk_ids": relevant_ids,
            "first_relevant_rank": first_hit_rank,
            "mrr": reciprocal_rank(
                retrieved_ids, relevant_ids
            )
        }

        metric_totals["mrr"] += question_metrics["mrr"]

        for k in ks:
            metrics = {
                f"recall@{k}": recall_at_k(
                    retrieved_ids, relevant_ids, k
                ),
                f"precision@{k}": precision_at_k(
                    retrieved_ids, relevant_ids, k
                ),
                f"ndcg@{k}": ndcg_at_k(
                    retrieved_ids, relevant_ids, k
                )
            }

            question_metrics.update(metrics)

            for name, value in metrics.items():
                metric_totals[name] += value

        results.append(question_metrics)

    averages = {
        name: round(value / evaluated, 4)
        for name, value in metric_totals.items()
    }

    return {
        "total_questions": evaluated,
        "metrics": averages,
        "individual_results": results
    }


def evaluate_queries(
    questions_path,
    search_function,
    output_dir,
    ks=(5, 10)
):
    questions = load_questions(questions_path)
    retrieved_by_query = {}

    for item in questions:
        query = item.get("question") or item.get("query")
        if query and query not in retrieved_by_query:
            retrieved_by_query[query] = search_function(query)

    report = _evaluate_predictions(questions, retrieved_by_query, ks=ks)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "evaluation_results.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\n========== EVALUATION RESULTS ==========")

    for name, value in report["metrics"].items():
        print(f"{name}: {value:.4f}")

    return report


def evaluate_methods(
    questions_path,
    method_results_by_query,
    output_dir,
    ks=(5, 10)
):
    """
    Evaluate multiple retrieval methods (e.g. dense, bm25, hybrid, reranked)
    using precomputed retrieval results for each query.
    """
    questions = load_questions(questions_path)

    methods_report = {}
    summary = {}

    for method_name, retrieved_by_query in method_results_by_query.items():
        method_eval = _evaluate_predictions(
            questions,
            retrieved_by_query,
            ks=ks
        )
        methods_report[method_name] = method_eval
        summary[method_name] = method_eval["metrics"]

    report = {
        "total_questions": len(questions),
        "ks": list(ks),
        "summary": summary,
        "methods": methods_report
    }

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "evaluation_results.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\n========== EVALUATION SUMMARY ==========")
    for method_name, metrics in summary.items():
        metric_str = " | ".join(
            f"{k}: {v:.4f}" for k, v in metrics.items()
        )
        print(f"[{method_name}] {metric_str}")

    return report


def generate_findings_markdown(
    metadata,
    comparison_results,
    evaluation_report=None,
    output_path=None
):
    """
    Generate a Markdown findings report summarizing dataset statistics,
    retrieval method comparison metrics, and per-query results.
    """
    lines = [
        "# Retrieval Findings Report",
        "",
        "## 1. Experiment Overview",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Dataset | `{metadata['dataset']}` |",
        f"| Documents Extracted | {metadata['total_documents']} |",
        f"| Total Pages | {metadata['total_pages']} |",
        f"| Total Chunks | {metadata['total_chunks']} |",
        f"| Embedding Model | `{metadata['embedding_model']}` |",
        f"| Embedding Shape | `{metadata['embedding_shape']}` |",
        f"| Reranker Model | `{metadata.get('reranker_model') or 'Disabled'}` |",
        f"| Retrieval `top_k` / `rrf_k` | {metadata['top_k']} / {metadata['rrf_k']} |",
        f"| Execution Time | {metadata['execution_time_seconds']}s |",
    ]

    res = metadata.get("resource_usage", {})
    if res:
        lines.append(
            f"| Process RAM | {res.get('ram_used_mb', 'N/A')} MB "
            f"(System {res.get('system_ram_percent', 'N/A')}%) |"
        )
        if "gpu_name" in res:
            lines.append(
                f"| GPU | {res['gpu_name']} "
                f"(Allocated: {res.get('gpu_allocated_mb', 'N/A')} MB, "
                f"Reserved: {res.get('gpu_reserved_mb', 'N/A')} MB) |"
            )

    if evaluation_report and evaluation_report.get("summary"):
        ks = evaluation_report.get("ks", [5, 10])
        metric_cols = []
        for k in ks:
            metric_cols.extend([f"recall@{k}", f"precision@{k}", f"ndcg@{k}"])
        metric_cols.append("mrr")

        lines.extend([
            "",
            "## 2. Evaluation Metrics Comparison",
            "",
            f"Evaluated on **{evaluation_report['total_questions']}** questions.",
            "",
            "| Method | " + " | ".join(metric_cols) + " |",
            "|---|" + "|".join(["---"] * len(metric_cols)) + "|"
        ])

        for method_name, metrics in evaluation_report["summary"].items():
            vals = [f"{metrics.get(col, 0.0):.4f}" for col in metric_cols]
            lines.append(f"| `{method_name}` | " + " | ".join(vals) + " |")

        best_mrr = max(
            evaluation_report["summary"].items(),
            key=lambda kv: kv[1].get("mrr", 0.0)
        )
        lines.extend([
            "",
            f"**Highest MRR:** `{best_mrr[0]}` ({best_mrr[1].get('mrr', 0.0):.4f})"
        ])

        # Per-question rank table
        methods = list(evaluation_report["methods"].keys())
        lines.extend([
            "",
            "### First Relevant Chunk Rank by Question",
            "",
            "| # | Question | " + " | ".join(f"`{m}`" for m in methods) + " |",
            "|---|---|" + "|".join(["---"] * len(methods)) + "|"
        ])

        num_q = evaluation_report["total_questions"]
        for i in range(num_q):
            q_text = evaluation_report["methods"][methods[0]]["individual_results"][i]["query"]
            ranks = []
            for m in methods:
                r = evaluation_report["methods"][m]["individual_results"][i]["first_relevant_rank"]
                ranks.append(str(r) if r is not None else "Miss")
            safe_q = q_text.replace("|", "\\|")
            lines.append(f"| {i + 1} | {safe_q} | " + " | ".join(ranks) + " |")

    if comparison_results:
        lines.extend([
            "",
            "## 3. Sample Top-1 Retrieval Comparison",
            "",
            "| # | Query | Dense Top-1 | BM25 Top-1 | Hybrid Top-1 | Reranked Top-1 |",
            "|---|---|---|---|---|---|"
        ])

        for i, entry in enumerate(comparison_results, start=1):
            def fmt_top1(method_key):
                items = entry.get("methods", {}).get(method_key) or []
                if not items:
                    return "-"
                top = items[0]
                return f"`{top['chunk_id']}` ({top['document_name']}, p.{top['page']})"

            safe_q = entry["query"].replace("|", "\\|")
            lines.append(
                f"| {i} | {safe_q} | {fmt_top1('dense')} | "
                f"{fmt_top1('bm25')} | {fmt_top1('hybrid')} | "
                f"{fmt_top1('reranked')} |"
            )

    content = "\n".join(lines) + "\n"

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(content, encoding="utf-8")

    return content
