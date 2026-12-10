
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


def evaluate_queries(
    questions_path,
    search_function,
    output_dir,
    ks=(5, 10)
):
    questions_path = Path(questions_path)

    with questions_path.open(
        "r", encoding="utf-8"
    ) as file:
        data = json.load(file)

    questions = (
        data["questions"]
        if isinstance(data, dict) and "questions" in data
        else data
    )

    if not isinstance(questions, list) or not questions:
        raise ValueError("No evaluation questions found.")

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

        retrieved = search_function(query)

        retrieved_ids = [
            result["chunk_id"]
            for result in retrieved
        ]

        evaluated += 1

        question_metrics = {
            "query": query,
            "retrieved_chunk_ids": retrieved_ids,
            "relevant_chunk_ids": relevant_ids,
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

    report = {
        "total_questions": evaluated,
        "metrics": averages,
        "individual_results": results
    }

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "evaluation_results.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    print("\n========== EVALUATION RESULTS ==========")

    for name, value in averages.items():
        print(f"{name}: {value:.4f}")

    return report
