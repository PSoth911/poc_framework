
import re
from rank_bm25 import BM25Okapi


def tokenize(text):
    return re.findall(
        r"[a-zA-Z]+(?:['-][a-zA-Z]+)*|\d+(?:[.,]\d+)*%?",
        text.lower()
    )


def build_bm25_index(chunks):
    if not chunks:
        raise ValueError("No chunks provided.")

    tokenized_corpus = [
        tokenize(chunk["content"])
        for chunk in chunks
    ]

    return BM25Okapi(tokenized_corpus)


def keyword_search(query, bm25, chunks, top_k=10):
    query_tokens = tokenize(query)

    if not query_tokens:
        return []

    scores = bm25.get_scores(query_tokens)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda idx: scores[idx],
        reverse=True
    )

    results = []

    for idx in ranked_indices[:top_k]:
        if scores[idx] <= 0:
            continue

        result = chunks[idx].copy()
        result["bm25_score"] = float(scores[idx])

        results.append(result)

    return results
