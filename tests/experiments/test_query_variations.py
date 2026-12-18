from retriever import get_vector_store


def test_query_variations():

    vector_store = get_vector_store()

    questions = [
        "Which college did I study at?",
        "What is the name of my college?",
        "Audisankara College of Engineering and Technology",
        "Where did I complete my B.Tech education?",
        "Education college institution name"
    ]

    for question in questions:

        print("\nQuestion:", question)
        print("=" * 60)

        results = vector_store.similarity_search_with_score(
            question,
            k=3,
            filter={"source": "Simhadri_CV.pdf"}
        )

        for index, (document, distance) in enumerate(results, start=1):

            print(f"\nResult {index}")
            print("Distance:", round(float(distance), 4))
            print("Source:", document.metadata.get("source"))
            print("Content:", document.page_content[:400])


if __name__ == "__main__":
    test_query_variations()