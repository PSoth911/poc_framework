
import argparse
import json
import time

from pathlib import Path

from src.config import load_config
from src.ingestion import ingest_documents
from src.chunking import create_chunks
from src.embedding import generate_embeddings
from src.dense_retrieval import build_dense_index
from src.keyword_search import build_bm25_index
from src.hybrid_retrieval import hybrid_search
from src.reranker import load_reranker, rerank
from src.evaluation import evaluate_queries
from src.resource_monitor import get_resource_usage


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Modular RAG Retrieval Benchmarking Framework"
    )

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Directory containing PDF documents"
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.json")
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None
    )

    parser.add_argument(
        "--questions",
        type=Path,
        default=None
    )

    parser.add_argument(
        "--evaluate",
        action="store_true"
    )

    parser.add_argument(
        "--query",
        action="append",
        default=[]
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=None
    )

    parser.add_argument(
        "--rrf-k",
        type=int,
        default=None
    )

    parser.add_argument(
        "--skip-rerank",
        action="store_true"
    )

    return parser.parse_args()


def save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


def main():
    args = parse_arguments()

    start_time = time.perf_counter()

    input_dir = args.input.resolve()

    if not input_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {input_dir}"
        )

    config = load_config(args.config)

    top_k = args.top_k or config["retrieval"]["top_k"]
    rrf_k = args.rrf_k or config["retrieval"]["rrf_k"]

    output_dir = (
        args.output.resolve()
        if args.output
        else Path("outputs") / input_dir.name
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n========================================")
    print(" RAG RETRIEVAL BENCHMARKING FRAMEWORK")
    print("========================================")

    print(f"Dataset: {input_dir}")
    print(f"Output: {output_dir}")

    # 1. Ingestion
    print("\n[1/7] Document ingestion")

    documents = ingest_documents(input_dir)

    save_json(
        documents,
        output_dir / "extracted_pages.json"
    )

    # 2. Chunking
    print("\n[2/7] Chunking")

    chunk_config = config["chunking"]

    chunks = create_chunks(
        documents,
        chunk_size=chunk_config["chunk_size"],
        chunk_overlap=chunk_config["chunk_overlap"]
    )

    save_json(chunks, output_dir / "chunks.json")

    # 3. Embedding
    print("\n[3/7] Embedding generation")

    embedding_config = config["embedding"]

    model, embeddings = generate_embeddings(
        chunks,
        model_name=embedding_config["model_name"],
        batch_size=embedding_config["batch_size"],
        normalize_embeddings=embedding_config.get(
            "normalize_embeddings", True
        )
    )

    import numpy as np

    np.save(output_dir / "embeddings.npy", embeddings)

    # 4. Build indexes
    print("\n[4/7] Building retrieval indexes")

    dense_index = build_dense_index(embeddings)

    bm25_index = build_bm25_index(chunks)

    # 5. Load reranker
    reranker_model = None

    if not args.skip_rerank:
        print("\n[5/7] Loading reranker")

        reranker_model = load_reranker(
            config["reranker"]["model_name"]
        )
    else:
        print("\n[5/7] Reranking disabled")

    def search_function(query):
        candidates = hybrid_search(
            query=query,
            model=model,
            dense_index=dense_index,
            bm25=bm25_index,
            chunks=chunks,
            top_k=top_k,
            rrf_k=rrf_k
        )

        if reranker_model is not None:
            return rerank(
                query,
                candidates,
                reranker_model,
                top_k=config["reranker"]["top_k"]
            )

        return candidates

    # 6. User queries
    print("\n[6/7] Retrieval")

    all_results = []

    for query in args.query:
        results = search_function(query)

        print(f"\nQuery: {query}")

        for rank, result in enumerate(results, start=1):
            print(
                f"\nRank {rank} | "
                f"{result['document_name']} | "
                f"Page {result['page']}"
            )

            print(f"Chunk ID: {result['chunk_id']}")
            print(result["content"][:300])

        all_results.append({
            "query": query,
            "results": results
        })

    save_json(
        all_results,
        output_dir / "retrieval_results.json"
    )

    # 7. Evaluation
    print("\n[7/7] Evaluation")

    if args.evaluate:
        if not args.questions:
            raise ValueError(
                "--questions is required with --evaluate"
            )

        report = evaluate_queries(
            questions_path=args.questions,
            search_function=search_function,
            output_dir=output_dir,
            ks=tuple(config["evaluation"]["ks"])
        )
    else:
        print("Evaluation skipped.")

    elapsed = time.perf_counter() - start_time

    resource_usage = get_resource_usage()

    save_json(
        {
            "dataset": str(input_dir),
            "total_documents": len(set(
                doc["document_id"] for doc in documents
            )),
            "total_pages": len(documents),
            "total_chunks": len(chunks),
            "embedding_shape": list(embeddings.shape),
            "top_k": top_k,
            "rrf_k": rrf_k,
            "reranking_enabled": reranker_model is not None,
            "execution_time_seconds": round(elapsed, 2),
            "resource_usage": resource_usage
        },
        output_dir / "experiment_metadata.json"
    )

    print("\n========================================")
    print(" PIPELINE COMPLETED")
    print("========================================")

    print(f"Documents: {len(set(d['document_id'] for d in documents))}")
    print(f"Pages: {len(documents)}")
    print(f"Chunks: {len(chunks)}")
    print(f"Execution time: {elapsed:.2f} seconds")
    print(f"Results saved in: {output_dir}")


if __name__ == "__main__":
    main()
