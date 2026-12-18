
from pathlib import Path
from pypdf import PdfReader
from langchain_core.documents import Document


BASE_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = BASE_DIR / "documents"


def load_all_pdfs():
    documents = []

    pdf_files = sorted(DOCUMENTS_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in: {DOCUMENTS_DIR}"
        )

    for pdf_path in pdf_files:
        print(f"Loading PDF: {pdf_path.name}")

        reader = PdfReader(str(pdf_path))

        for page_number, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""

            if page_text.strip():
                document = Document(
                    page_content=page_text,
                    metadata={
                        "source": pdf_path.name,
                        "page": page_number
                    }
                )

                documents.append(document)

    if not documents:
        raise ValueError("No readable text found in the PDF files.")

    return documents


if __name__ == "__main__":
    loaded_documents = load_all_pdfs()

    print("\nTotal pages loaded:", len(loaded_documents))

    for document in loaded_documents:
        print(
            f"Source: {document.metadata['source']} | "
            f"Page: {document.metadata['page']} | "
            f"Characters: {len(document.page_content)}"
        )
