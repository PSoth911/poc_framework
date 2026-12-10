
import fitz
from pathlib import Path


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
            with fitz.open(pdf_path) as pdf:
                for page_number, page in enumerate(pdf, start=1):
                    text = page.get_text("text").strip()

                    if not text:
                        continue

                    documents.append({
                        "document_id": pdf_path.stem,
                        "document_name": pdf_path.name,
                        "source_path": str(pdf_path.resolve()),
                        "page": page_number,
                        "content": text
                    })

        except Exception as exc:
            print(f"WARNING: Could not read {pdf_path.name}: {exc}")

    if not documents:
        raise ValueError(
            "No extractable text found. Scanned PDFs may require OCR."
        )

    print(f"Extracted {len(documents)} pages.")

    return documents
