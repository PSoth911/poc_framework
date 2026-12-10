
from src.dense_retrieval import dense_search
from src.keyword_search import keyword_search


def reciprocal_rank_fusion(
    ranked_lists,
    rrf_k=60
):
    fused_scores = {}
    chunk_lookup = {}

    for ranked_list in ranked_lists:
        for rank, chunk in enumerate(ranked_list, start=1):
            chunk_id = chunk["chunk_id"]

            fused_scores[chunk_id] = (
                fused_scores.get(chunk_id, 0.0)
                + 1.0 / (rrf_k + rank)
            )

            chunk_lookup[chunk_id] = chunk

    ranked_ids = sorted(
        fused_scores,
        key=lambda chunk_id: fused_scores[chunk_id],
        reverse=True
    )

    results = []

    for chunk_id in ranked_ids:
        result = chunk_lookup[chunk_id].copy()
        result["rrf_score"] = fused_scores[chunk_id]
        results.append(result)

    return results


def hybrid_search(
    query,
    model,
    dense_index,
    bm25,
    chunks,
    top_k=10,
    rrf_k=60
):
    dense_results = dense_search(
        query, model, dense_index, chunks, top_k
    )

    keyword_results = keyword_search(
        query, bm25, chunks, top_k
    )

    results = reciprocal_rank_fusion(
        [dense_results, keyword_results],
        rrf_k=rrf_k
    )

    return results[:top_k]
