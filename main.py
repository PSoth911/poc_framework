import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.chunking import create_chunks
from src.config import load_config
from src.dense_retrieval import build_dense_index, dense_search
from src.embedding import generate_embeddings, load_embedding_model
from src.evaluation import (
    evaluate_methods,
    generate_findings_markdown,
    load_questions,
)
from src.hybrid_retrieval import hybrid_search
from src.ingestion import ingest_documents, save_extracted_per_pdf
from src.keyword_search import build_bm25_index, keyword_search
from src.reranker import load_reranker, rerank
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
        default=None,
        help="Path to JSON file with test queries and target_chunk_ids"
    )

    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Run retrieval evaluation metrics across all methods"
    )

    parser.add_argument(
        "--query",
        action="append",
        default=[],
        help="Ad-hoc query to run (can be specified multiple times)"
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

    parser.add_argument(
        "--use-cache",
        action="store_true",
        help="Reuse existing chunks.json and embeddings.npy in the output directory"
    )

    return parser.parse_args()


def save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


def resolve_output_dir(input_dir, output_arg):
    if output_arg:
        return output_arg.resolve()

    folder_name = (
        input_dir.parent.name
        if input_dir.name.lower() in {"pdfs", "raw_pdfs"}
        else input_dir.name
    )
    return (Path("outputs") / folder_name).resolve()


def resolve_questions_path(input_dir, questions_arg):
    if questions_arg:
        return questions_arg.resolve()

    candidates = [
        input_dir.parent / "questions.json",
        input_dir / "questions.json",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    return None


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
    rerank_top_k = config["reranker"]["top_k"]

    output_dir = resolve_output_dir(input_dir, args.output)
    extracted_dir = output_dir / "extracted"
    results_dir = output_dir / "results"

    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    questions_path = resolve_questions_path(input_dir, args.questions)

    print("\n========================================")
    print(" RAG RETRIEVAL BENCHMARKING FRAMEWORK")
    print("========================================")

    print(f"Dataset: {input_dir}")
    print(f"Output:  {output_dir}")
    if questions_path:
        print(f"Questions: {questions_path}")

    embedding_config = config["embedding"]
    chunks_path = output_dir / "chunks.json"
    embeddings_path = output_dir / "embeddings.npy"

    used_cache = (
        args.use_cache
        and chunks_path.is_file()
        and embeddings_path.is_file()
    )

    if used_cache:
        print("\n[1-3/7] Loading cached chunks and embeddings")
        with chunks_path.open("r", encoding="utf-8") as file:
            chunks = json.load(file)
        embeddings = np.load(embeddings_path)
        model = load_embedding_model(embedding_config["model_name"])
        total_documents = len({c["document_id"] for c in chunks})
        total_pages = len({(c["document_id"], c["page"]) for c in chunks})
        print(
            f"Loaded {len(chunks)} cached chunks from {total_documents} documents."
        )
    else:
        # 1. Ingestion
        print("\n[1/7] Document ingestion")

        documents = ingest_documents(input_dir)
        save_extracted_per_pdf(documents, extracted_dir)

        total_documents = len({doc["document_id"] for doc in documents})
        total_pages = len(documents)

        # 2. Chunking
        print("\n[2/7] Chunking")

        chunk_config = config["chunking"]

        chunks = create_chunks(
            documents,
            chunk_size=chunk_config["chunk_size"],
            chunk_overlap=chunk_config["chunk_overlap"]
        )

        save_json(chunks, chunks_path)

        # 3. Embedding
        print("\n[3/7] Embedding generation")

        model, embeddings = generate_embeddings(
            chunks,
            model_name=embedding_config["model_name"],
            batch_size=embedding_config["batch_size"],
            normalize_embeddings=embedding_config.get(
                "normalize_embeddings", True
            )
        )

        np.save(embeddings_path, embeddings)

        save_json(
            {
                "model_name": embedding_config["model_name"],
                "batch_size": embedding_config["batch_size"],
                "normalize_embeddings": embedding_config.get(
                    "normalize_embeddings", True
                ),
                "total_chunks": len(chunks),
                "embedding_dim": int(embeddings.shape[1]),
                "embedding_shape": list(embeddings.shape),
                "dtype": str(embeddings.dtype)
            },
            output_dir / "embedding_metadata.json"
        )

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

    # Gather queries from --query and/or questions.json
    queries = list(args.query)
    questions_data = []

    if questions_path:
        questions_data = load_questions(questions_path)
        for item in questions_data:
            q = item.get("question") or item.get("query")
            if q and q not in queries:
                queries.append(q)

    # 6. Retrieval & Method Comparison
    print("\n[6/7] Retrieval & method comparison")

    hybrid_outputs = []
    reranked_outputs = []
    comparison_outputs = []

    method_results_by_query = {
        "dense": {},
        "bm25": {},
        "hybrid": {},
    }
    if reranker_model is not None:
        method_results_by_query["reranked"] = {}

    for query in queries:
        dense_res = dense_search(
            query, model, dense_index, chunks, top_k=top_k
        )
        bm25_res = keyword_search(
            query, bm25_index, chunks, top_k=top_k
        )
        hybrid_res = hybrid_search(
            query=query,
            model=model,
            dense_index=dense_index,
            bm25=bm25_index,
            chunks=chunks,
            top_k=top_k,
            rrf_k=rrf_k
        )

        method_results_by_query["dense"][query] = dense_res
        method_results_by_query["bm25"][query] = bm25_res
        method_results_by_query["hybrid"][query] = hybrid_res

        hybrid_outputs.append({
            "query": query,
            "results": hybrid_res
        })

        methods_entry = {
            "dense": dense_res,
            "bm25": bm25_res,
            "hybrid": hybrid_res,
        }

        final_res = hybrid_res
        if reranker_model is not None:
            reranked_res = rerank(
                query,
                hybrid_res,
                reranker_model,
                top_k=rerank_top_k
            )
            method_results_by_query["reranked"][query] = reranked_res
            reranked_outputs.append({
                "query": query,
                "results": reranked_res
            })
            methods_entry["reranked"] = reranked_res
            final_res = reranked_res

        comparison_outputs.append({
            "query": query,
            "methods": methods_entry
        })

        # Print top 3 for ad-hoc --query arguments
        if query in args.query:
            print(f"\nQuery: {query}")
            for rank, result in enumerate(final_res[:3], start=1):
                print(
                    f"  Rank {rank} | {result['document_name']} | "
                    f"Page {result['page']} | Chunk {result['chunk_id']}"
                )
                print(f"    {result['content'][:220]}")

    save_json(hybrid_outputs, results_dir / "hybrid_retrieval_results.json")

    if reranker_model is not None:
        save_json(reranked_outputs, results_dir / "reranked_results.json")

    save_json(
        comparison_outputs,
        results_dir / "retrieval_comparison_results.json"
    )

    if queries:
        print(f"Ran retrieval comparison for {len(queries)} queries.")
    else:
        print("No queries or questions.json provided.")

    # 7. Evaluation
    print("\n[7/7] Evaluation")

    evaluation_report = None
    should_evaluate = args.evaluate or (
        questions_path is not None
        and any(
            item.get("target_chunk_ids")
            or item.get("relevant_chunk_ids")
            or item.get("relevant_ids")
            for item in questions_data
        )
    )

    if should_evaluate:
        if not questions_path:
            raise ValueError(
                "--questions is required with --evaluate "
                "(or place questions.json in the dataset folder)."
            )

        evaluation_report = evaluate_methods(
            questions_path=questions_path,
            method_results_by_query=method_results_by_query,
            output_dir=results_dir,
            ks=tuple(config["evaluation"]["ks"])
        )
    else:
        print("Evaluation skipped.")

    elapsed = time.perf_counter() - start_time
    resource_usage = get_resource_usage()

    metadata = {
        "dataset": str(input_dir),
        "questions_file": str(questions_path) if questions_path else None,
        "used_cache": used_cache,
        "total_documents": total_documents,
        "total_pages": total_pages,
        "total_chunks": len(chunks),
        "embedding_model": embedding_config["model_name"],
        "embedding_shape": list(embeddings.shape),
        "top_k": top_k,
        "rrf_k": rrf_k,
        "reranking_enabled": reranker_model is not None,
        "reranker_model": (
            config["reranker"]["model_name"]
            if reranker_model is not None
            else None
        ),
        "execution_time_seconds": round(elapsed, 2),
        "resource_usage": resource_usage
    }

    save_json(metadata, output_dir / "experiment_metadata.json")

    generate_findings_markdown(
        metadata=metadata,
        comparison_results=comparison_outputs,
        evaluation_report=evaluation_report,
        output_path=results_dir / "retrieval-findings.md"
    )

    print("\n========================================")
    print(" PIPELINE COMPLETED")
    print("========================================")

    print(f"Documents: {total_documents}")
    print(f"Pages: {total_pages}")
    print(f"Chunks: {len(chunks)}")
    print(f"Execution time: {elapsed:.2f} seconds")
    print(f"Results saved in: {output_dir}")


if __name__ == "__main__":
    main()
