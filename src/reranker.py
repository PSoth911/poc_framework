
from sentence_transformers import CrossEncoder


def load_reranker(
    model_name="BAAI/bge-reranker-v2-m3"
):
    print(f"Loading reranker: {model_name}")

    return CrossEncoder(model_name)


def rerank(
    query,
    candidates,
    model,
    top_k=5
):
    if not candidates:
        return []

    pairs = [
        (query, chunk["content"])
        for chunk in candidates
    ]

    scores = model.predict(
        pairs,
        show_progress_bar=False
    )

    results = []

    for chunk, score in zip(candidates, scores):
        result = chunk.copy()
        result["reranker_score"] = float(score)
        results.append(result)

    results.sort(
        key=lambda item: item["reranker_score"],
        reverse=True
    )

    return results[:top_k]
