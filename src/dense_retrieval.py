
import faiss
import numpy as np


def build_dense_index(embeddings):
    embeddings = np.asarray(embeddings, dtype=np.float32)

    if embeddings.ndim != 2 or len(embeddings) == 0:
        raise ValueError("Embeddings must be a non-empty 2D array.")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    return index


def dense_search(query, model, index, chunks, top_k=10):
    query_vector = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    query_vector = np.asarray(query_vector, dtype=np.float32)

    scores, indices = index.search(
        query_vector,
        min(top_k, len(chunks))
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue

        result = chunks[int(idx)].copy()
        result["dense_score"] = float(score)

        results.append(result)

    return results
