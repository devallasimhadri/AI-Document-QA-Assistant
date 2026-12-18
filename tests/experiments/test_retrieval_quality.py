
from retriever import get_vector_store


def inspect_retrieval(question, k=10):

    vector_store = get_vector_store()

    # Retrieve raw Chroma distances
    results = vector_store.similarity_search_with_score(
        question,
        k=k
    )

    print("\n" + "=" * 70)
    print("QUESTION:", question)
    print("=" * 70)

    for index, (document, distance) in enumerate(results, start=1):

        print(f"\nResult {index}")
        print("-" * 50)

        print("Raw distance:", round(float(distance), 4))
        print("Source:", document.metadata.get("source", "MISSING"))
        print("Page:", document.metadata.get("page", "MISSING"))

        print("\nContent:")
        print(document.page_content[:400])

    print("\n" + "=" * 70)


if __name__ == "__main__":

    questions = [
        "What is my educational qualification?",
        "Which college did I study at?",
        "Where is my college located?",
        "What is Retrieval Augmented Generation?",
        "Explain LangChain."
    ]

    for question in questions:
        inspect_retrieval(question, k=10)
