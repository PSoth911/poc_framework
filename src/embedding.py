import numpy as np
import torch
from sentence_transformers import SentenceTransformer


def load_embedding_model(model_name="BAAI/bge-m3"):
    print(f"Loading embedding model: {model_name}")

    model_kwargs = {}
    if torch.cuda.is_available():
        model_kwargs["dtype"] = torch.float16

    return SentenceTransformer(
        model_name,
        model_kwargs=model_kwargs or None
    )


def generate_embeddings(
    chunks,
    model_name="BAAI/bge-m3",
    batch_size=16,
    normalize_embeddings=True
):
    if not chunks:
        raise ValueError("No chunks to embed.")

    model = load_embedding_model(model_name)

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
