
import hashlib
from pathlib import Path

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_chroma import Chroma

from embeddings import get_embedding_model
from text_splitter import split_documents


# --------------------------------------------------
# Project paths and configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
VECTORSTORE_PATH = BASE_DIR / "vectorstore"

COLLECTION_NAME = "document_collection"

# Apply section-aware chunking only to this resume PDF
RESUME_FILENAME = "simhadri_cv.pdf"


# --------------------------------------------------
# Main PDF indexing function
# --------------------------------------------------

def index_pdf(pdf_path: str) -> int:
    """
    Load a PDF, split its text into chunks, generate embeddings,
    and store the chunks in ChromaDB.

    Resume PDF:
        Section-aware chunking

    Other PDFs:
        Recursive character chunking

    Returns:
        Number of chunks indexed.
    """

    # Step 1: Resolve and validate PDF path

    pdf_path = Path(pdf_path)

    if not pdf_path.is_absolute():
        pdf_path = BASE_DIR / pdf_path

    pdf_path = pdf_path.resolve()

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    if not pdf_path.is_file():
        raise ValueError(
            f"Path is not a file: {pdf_path}"
        )

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(
            f"Invalid file type. Expected PDF: {pdf_path}"
        )

    print(f"Processing PDF: {pdf_path.name}")


    # Step 2: Read PDF pages

    try:
        reader = PdfReader(str(pdf_path))

        if reader.is_encrypted:
            decrypt_status = reader.decrypt("")

            if decrypt_status == 0:
                raise ValueError(
                    "PDF requires a password or cannot be decrypted."
                )

    except ValueError:
        raise

    except Exception as exc:
        raise ValueError(
            f"Unable to read PDF: {pdf_path.name}"
        ) from exc

    documents = []

    for page_number, page in enumerate(
        reader.pages,
        start=1,
    ):
        try:
            text = page.extract_text() or ""

        except Exception as exc:
            print(
                f"Warning: Could not extract text "
                f"from page {page_number}: {exc}"
            )
            continue

        if text.strip():
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": pdf_path.name,
                        "page": page_number,
                    },
                )
            )

    if not documents:
        raise ValueError(
            "No readable text found in this PDF."
        )

    print(f"Pages with readable text: {len(documents)}")


    # Step 3: Select chunking strategy

    section_aware = (
        pdf_path.name.lower() == RESUME_FILENAME
    )

    chunks = split_documents(
        documents,
        section_aware=section_aware,
    )

    if not chunks:
        raise ValueError(
            "No chunks were generated from this PDF."
        )

    print(f"Chunks generated: {len(chunks)}")


    # Step 4: Ensure chunk metadata is available

    for chunk in chunks:
        chunk.metadata.setdefault(
            "source",
            pdf_path.name,
        )

        chunk.metadata.setdefault(
            "page",
            1,
        )


    # Step 5: Generate stable chunk IDs

    ids = []

    for index, chunk in enumerate(chunks):
        unique_text = (
            f"{chunk.metadata.get('source', pdf_path.name)}_"
            f"{chunk.metadata.get('page', 1)}_"
            f"{chunk.metadata.get('section', '')}_"
            f"{index}_"
            f"{chunk.page_content}"
        )

        chunk_id = hashlib.sha256(
            unique_text.encode("utf-8")
        ).hexdigest()

        ids.append(chunk_id)


    # Step 6: Load embedding model

    print("Loading embedding model...")

    embeddings = get_embedding_model()


    # Step 7: Connect to ChromaDB

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(VECTORSTORE_PATH),
    )


    # Step 8: Remove previously indexed chunks
    # belonging to this same PDF filename

    existing = vector_store.get(
        where={
            "source": pdf_path.name,
        }
    )

    existing_ids = existing.get("ids", [])

    if existing_ids:
        vector_store.delete(
            ids=existing_ids,
        )

        print(
            f"Deleted previous chunks: {len(existing_ids)}"
        )


    # Step 9: Store new chunks in ChromaDB

    vector_store.add_documents(
        documents=chunks,
        ids=ids,
    )


    # Step 10: Display indexing summary

    print("\nPDF indexed successfully!")
    print(f"File: {pdf_path.name}")

    print(
        "Chunking strategy: "
        f"{'Section-Aware' if section_aware else 'Recursive'}"
    )

    print(f"Total chunks indexed: {len(chunks)}")

    print(f"ChromaDB collection: {COLLECTION_NAME}")

    print(f"Vector store location: {VECTORSTORE_PATH}")

    return len(chunks)
