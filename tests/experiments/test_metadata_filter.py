from retriever import get_retriever

def test_resume_questions():

    retriever = get_retriever(
        source="Simhadri_CV.pdf",
        k=10
    )

    questions = [
        "Which college did I study at?",
        "What is my educational qualification?",
        "Where is my college located?"
    ]

    for question in questions:

        print("\nQuestion:", question)
        print("=" * 60)

        results = retriever.invoke(question)

        for index, document in enumerate(results, start=1):

            print(f"\nResult {index}")
            print("Source:", document.metadata.get("source"))
            print("Page:", document.metadata.get("page"))
            print("Content:", document.page_content[:300])


if __name__ == "__main__":
    test_resume_questions()