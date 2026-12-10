
import numpy as np
from sentence_transformers import SentenceTransformer


def generate_embeddings(
    chunks,
    model_name="BAAI/bge-m3",
    batch_size=16,
    normalize_embeddings=True
):
    if not chunks:
        raise ValueError("No chunks to embed.")

    print(f"Loading embedding model: {model_name}")

    model = SentenceTransformer(model_name)

    texts = [chunk["content"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=normalize_embeddings,
        convert_to_numpy=True
    )

    embeddings = np.asarray(embeddings, dtype=np.float32)

    print(f"Embedding shape: {embeddings.shape}")

    return model, embeddings
