
from pathlib import Path

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_chroma import Chroma

from embeddings import get_embedding_model
from text_splitter import split_documents


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
RESUME_PATH = BASE_DIR / "documents" / "Simhadri_CV.pdf"

TOP_K = 3

TEST_QUESTIONS = [
    {
        "question": "Which college did I graduate from?",
        "expected": ["Audisankara College"],
    },
    {
        "question": "What is the name of my engineering college?",
        "expected": ["Audisankara College"],
    },
    {
        "question": "Where is my college located?",
        "expected": ["Gudur"],
    },
    {
        "question": "Which degree did I complete?",
        "expected": ["Bachelor of Technology"],
    },
    {
        "question": "What is my engineering specialization?",
        "expected": ["Computer Science and Engineering"],
    },
    {
        "question": "When did I complete my B.Tech?",
        "expected": ["May 2024"],
    },
    {
        "question": "When did I start my engineering education?",
        "expected": ["Sep. 2020"],
    },
    {
        "question": "Where did I complete my degree?",
        "expected": ["Gudur"],
    },
    {
        "question": "Which company did I intern at?",
        "expected": ["PySpiders"],
    },
    {
        "question": "What was my internship role?",
        "expected": ["Python Full Stack Intern"],
    },
    {
        "question": "Where did I complete my internship?",
        "expected": ["Bengaluru, India"],
    },
    {
        "question": "Which backend framework did I use?",
        "expected": ["Django"],
    },
    {
        "question": "Which database did I work with?",
        "expected": ["MySQL"],
    },
    {
        "question": "What frontend technologies did I use?",
        "expected": ["HTML", "CSS", "JavaScript"],
    },
    {
        "question": "What is the name of my bookstore project?",
        "expected": ["Online Bookstore App"],
    },
    {
        "question": "What features did my bookstore application have?",
        "expected": ["shopping cart"],
    },
    {
        "question": "Which API did I use in my weather application?",
        "expected": ["OpenWeatherMap"],
    },
    {
        "question": "What does my weather application display?",
        "expected": ["weather metrics"],
    },
    {
        "question": "Which version control platform is listed in my resume?",
        "expected": ["Git Hub"],
    },
    {
        "question": "What leadership experience did I mention?",
        "expected": ["mentored a team"],
    },
]


# --------------------------------------------------
# Load resume PDF
# --------------------------------------------------

def load_resume():
    if not RESUME_PATH.exists():
        raise FileNotFoundError(
            f"Resume PDF not found: {RESUME_PATH}"
        )

    reader = PdfReader(str(RESUME_PATH))

    documents = []

    for page_number, page in enumerate(
        reader.pages,
        start=1,
    ):
        text = page.extract_text() or ""

        if text.strip():
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": RESUME_PATH.name,
                        "page": page_number,
                    },
                )
            )

    if not documents:
        raise ValueError(
            "No readable text found in resume."
        )

    return documents


# --------------------------------------------------
# Build isolated vector stores
# --------------------------------------------------

def build_vector_store(
    chunks,
    embeddings,
    collection_name,
):
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection_name,
    )


# --------------------------------------------------
# Evaluate retrieval
# --------------------------------------------------

def evaluate_strategy(
    strategy_name,
    vector_store,
):
    rank1_hits = 0
    recall3_hits = 0

    results = []

    print("\n" + "=" * 65)
    print(f"STRATEGY: {strategy_name}")
    print("=" * 65)

    for index, test in enumerate(
        TEST_QUESTIONS,
        start=1,
    ):
        question = test["question"]
        expected_terms = test["expected"]

        retrieved_docs = vector_store.similarity_search(
            question,
            k=TOP_K,
        )

        relevant_rank = None

        for rank, document in enumerate(
            retrieved_docs,
            start=1,
        ):
            content = document.page_content.lower()

            if any(
                term.lower() in content
                for term in expected_terms
            ):
                relevant_rank = rank
                break

        rank1 = relevant_rank == 1
        recall3 = relevant_rank is not None

        if rank1:
            rank1_hits += 1

        if recall3:
            recall3_hits += 1

        results.append(
            {
                "question": question,
                "rank": relevant_rank,
                "rank1": rank1,
                "recall3": recall3,
            }
        )

        if relevant_rank is None:
            status = "MISS"
        elif relevant_rank == 1:
            status = "RANK 1"
        else:
            status = f"RANK {relevant_rank}"

        print(f"\nQ{index}: {question}")
        print(f"Expected evidence: {expected_terms}")
        print(f"Relevant chunk rank: {status}")

        if retrieved_docs:
            print(
                "Top chunk preview:",
                retrieved_docs[0].page_content[:180]
                .replace("\n", " "),
            )

    total = len(TEST_QUESTIONS)

    rank1_accuracy = (
        rank1_hits / total
    ) * 100

    recall3_accuracy = (
        recall3_hits / total
    ) * 100

    print("\n" + "-" * 65)
    print(f"Total questions: {total}")
    print(f"Rank 1 hits: {rank1_hits}/{total}")
    print(f"Rank 1 accuracy: {rank1_accuracy:.2f}%")
    print(f"Recall@3 hits: {recall3_hits}/{total}")
    print(f"Recall@3: {recall3_accuracy:.2f}%")
    print("-" * 65)

    return {
        "strategy": strategy_name,
        "rank1_hits": rank1_hits,
        "recall3_hits": recall3_hits,
        "rank1_accuracy": rank1_accuracy,
        "recall3": recall3_accuracy,
        "results": results,
    }


# --------------------------------------------------
# Main evaluation
# --------------------------------------------------

def main():
    print("Loading resume PDF...")

    documents = load_resume()

    print("Loading embedding model...")

    embeddings = get_embedding_model()

    print("Generating baseline chunks...")

    baseline_chunks = split_documents(
        documents,
        section_aware=False,
    )

    print("Generating section-aware chunks...")

    section_chunks = split_documents(
        documents,
        section_aware=True,
    )

    print(f"Baseline chunk count: {len(baseline_chunks)}")
    print(f"Section-aware chunk count: {len(section_chunks)}")

    print("\nCreating isolated test collections...")

    baseline_store = build_vector_store(
        baseline_chunks,
        embeddings,
        "expanded_baseline_test",
    )

    section_store = build_vector_store(
        section_chunks,
        embeddings,
        "expanded_section_test",
    )

    baseline_results = evaluate_strategy(
        "Baseline Recursive Chunking",
        baseline_store,
    )

    section_results = evaluate_strategy(
        "Section-Aware Chunking",
        section_store,
    )

    print("\n" + "=" * 65)
    print("FINAL COMPARISON")
    print("=" * 65)

    print(
        f"Baseline Rank 1: "
        f"{baseline_results['rank1_accuracy']:.2f}%"
    )

    print(
        f"Section-Aware Rank 1: "
        f"{section_results['rank1_accuracy']:.2f}%"
    )

    print(
        f"Baseline Recall@3: "
        f"{baseline_results['recall3']:.2f}%"
    )

    print(
        f"Section-Aware Recall@3: "
        f"{section_results['recall3']:.2f}%"
    )

    improvement = (
        section_results["rank1_accuracy"]
        - baseline_results["rank1_accuracy"]
    )

    print(
        f"\nRank 1 improvement: {improvement:+.2f} "
        "percentage points"
    )

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()
