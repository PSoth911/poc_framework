import hashlib
import re


def create_chunks(documents, chunk_size=500, chunk_overlap=100):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("Invalid chunk_overlap")

    chunks = []
    step = chunk_size - chunk_overlap

    for document in documents:
        words = re.findall(r"\S+", document["content"])

        if not words:
            continue

        for start in range(0, len(words), step):
            chunk_words = words[start:start + chunk_size]

            if not chunk_words:
                break

            content = " ".join(chunk_words)

            identity = (
                f'{document["document_id"]}|'
                f'{document["page"]}|{start}|{content}'
            )

            chunk_id = hashlib.sha256(
                identity.encode("utf-8")
            ).hexdigest()[:16]

            chunks.append({
                "chunk_id": chunk_id,
                "document_id": document["document_id"],
                "document_name": document["document_name"],
                "source_path": document["source_path"],
                "page": document["page"],
                "chunk_type": "text",
                "content": content
            })

            if start + chunk_size >= len(words):
                break

    print(f"Created {len(chunks)} chunks.")

    return chunks
