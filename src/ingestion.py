import json
from collections import defaultdict
from pathlib import Path

import pymupdf


def ingest_documents(input_dir):
    input_dir = Path(input_dir)

    if not input_dir.is_dir():
        raise FileNotFoundError(f"Directory not found: {input_dir}")

    pdf_files = sorted(input_dir.rglob("*.pdf"))

    if not pdf_files:
        raise ValueError(f"No PDF files found in {input_dir}")

    documents = []

    for pdf_path in pdf_files:
        print(f"Extracting: {pdf_path.name}")

        try:
            with pymupdf.open(pdf_path) as pdf:
                extracted_pages = 0
                for page_number, page in enumerate(pdf, start=1):
                    text = page.get_text("text").strip()

                    if not text:
                        continue

                    extracted_pages += 1
                    documents.append({
                        "document_id": pdf_path.stem,
                        "document_name": pdf_path.name,
                        "source_path": str(pdf_path.resolve()),
                        "page": page_number,
                        "content": text
                    })

                if extracted_pages == 0:
                    print(
                        f"WARNING: No extractable text in {pdf_path.name} "
                        "(may be a scanned PDF requiring OCR)."
                    )

        except Exception as exc:
            print(f"WARNING: Could not read {pdf_path.name}: {exc}")

    if not documents:
        raise ValueError(
            "No extractable text found. Scanned PDFs may require OCR."
        )

    print(f"Extracted {len(documents)} pages.")

    return documents


def save_extracted_per_pdf(documents, extracted_dir):
    """
    Save extracted pages as one JSON file per PDF document.
    """
    extracted_dir = Path(extracted_dir)
    extracted_dir.mkdir(parents=True, exist_ok=True)

    grouped = defaultdict(list)
    for page in documents:
        grouped[page["document_id"]].append(page)

    saved_paths = []
    for document_id, pages in sorted(grouped.items()):
        first = pages[0]
        payload = {
            "document_id": document_id,
            "document_name": first["document_name"],
            "source_path": first["source_path"],
            "total_pages": len(pages),
            "pages": [
                {
                    "page": item["page"],
                    "content": item["content"]
                }
                for item in pages
            ]
        }

        out_path = extracted_dir / f"{document_id}.json"
        with out_path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=4, ensure_ascii=False)

        saved_paths.append(out_path)

    print(
        f"Saved {len(saved_paths)} per-PDF extracted JSON files "
        f"in {extracted_dir}"
    )

    return saved_paths
