
from pathlib import Path

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_chroma import Chroma

from embeddings import get_embedding_model
from text_splitter import split_documents
from test_section_chunking import (
    split_into_sections,
    section_aware_chunks,
)


BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "documents" / "Simhadri_CV.pdf"

QUESTIONS = [
    "Which college did I graduate from?",
    "Where did I complete my B.Tech?",
    "What is my college name?",
    "What is my educational qualification?",
]

EXPECTED_KEYWORD = (
    "Audisankara College of Engineering and Technology"
)


def load_resume_documents():
    reader = PdfReader(str(PDF_PATH))
    documents = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": PDF_PATH.name,
                        "page": page_number,
                    },
                )
            )

    return documents


def get_baseline_chunks():
    documents = load_resume_documents()
    return split_documents(documents)


def get_section_chunks():
    text = "\n".join(
        page.page_content
        for page in load_resume_documents()
    )

    sections = split_into_sections(text)

    return section_aware_chunks(sections)



def evaluate(name, chunks, embeddings, collection_name):

    print(f"\n{'=' * 70}")
    print(f"RETRIEVAL TEST: {name}")
    print(f"Total chunks: {len(chunks)}")
    print("=" * 70)

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection_name,
    )

    recall_at_3 = 0
    rank_1_hits = 0

    for question in QUESTIONS:

        results = vector_store.similarity_search_with_score(
            question,
            k=3,
        )

        expected_rank = None

        print(f"\nQuestion: {question}")

        for rank, (doc, score) in enumerate(results, start=1):

            contains_expected = (
                EXPECTED_KEYWORD.lower()
                in doc.page_content.lower()
            )

            if contains_expected:
                expected_rank = rank

            print(
                f"Rank {rank} | Score: {score:.4f} | "
                f"Section: {doc.metadata.get('section', 'Baseline')} "
                f"| College chunk: {contains_expected}"
            )

            print(doc.page_content[:250].replace("\n", " "))
            print("-" * 50)

        if expected_rank is not None:
            recall_at_3 += 1

            if expected_rank == 1:
                rank_1_hits += 1

    print("\n===== METRICS =====")
    print(f"Recall@3: {recall_at_3}/{len(QUESTIONS)}")
    print(f"Rank 1 hits: {rank_1_hits}/{len(QUESTIONS)}")



def main():

    embeddings = get_embedding_model()

    baseline_chunks = get_baseline_chunks()
    section_chunks = get_section_chunks()

    evaluate(
        "Baseline Recursive Chunking",
        baseline_chunks,
        embeddings,
        "resume_baseline_test",
    )

    evaluate(
        "Section-Aware Chunking",
        section_chunks,
        embeddings,
        "resume_section_test",
    )


if __name__ == "__main__":
    main()
