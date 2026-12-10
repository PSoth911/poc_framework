
import json
from pathlib import Path


def load_config(config_path):
    """
    Load configuration settings from a JSON file.
    """

    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    validate_config(config)

    return config


def validate_config(config):
    """
    Validate required configuration sections and values.
    """

    required_sections = [
        "ingestion",
        "chunking",
        "embedding",
        "retrieval",
        "reranker",
        "evaluation"
    ]

    for section in required_sections:
        if section not in config:
            raise ValueError(
                f"Missing configuration section: {section}"
            )

    chunk_size = config["chunking"]["chunk_size"]
    chunk_overlap = config["chunking"]["chunk_overlap"]

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be >= 0 and < chunk_size"
        )

    batch_size = config["embedding"]["batch_size"]

    if batch_size <= 0:
        raise ValueError("batch_size must be greater than 0")

    top_k = config["retrieval"]["top_k"]
    rrf_k = config["retrieval"]["rrf_k"]

    if top_k <= 0:
        raise ValueError("top_k must be greater than 0")

    if rrf_k <= 0:
        raise ValueError("rrf_k must be greater than 0")

    rerank_top_k = config["reranker"]["top_k"]

    if rerank_top_k <= 0:
        raise ValueError("reranker top_k must be greater than 0")

    print("Configuration validation passed.")
