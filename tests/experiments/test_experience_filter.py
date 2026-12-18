
from vector_store import create_vector_store

vector_store = create_vector_store()

questions = [
    "What was my internship role?",
    "Where did I complete my internship?",
]

for question in questions:
    print("\n" + "=" * 70)
    print("QUESTION:", question)

    print("\n--- Normal Similarity Search ---")

    normal_results = vector_store.similarity_search(
        question,
        k=3
    )

    for rank, doc in enumerate(normal_results, start=1):
        print(f"\nRank {rank}")
        print("Section:", doc.metadata.get("section"))
        print("Source:", doc.metadata.get("source"))
        print("Content:", doc.page_content[:300])

    print("\n--- Experience Section Filter ---")

    filtered_results = vector_store.similarity_search(
        question,
        k=3,
        filter={"section": "Experience"}
    )

    for rank, doc in enumerate(filtered_results, start=1):
        print(f"\nRank {rank}")
        print("Section:", doc.metadata.get("section"))
        print("Source:", doc.metadata.get("source"))
        print("Content:", doc.page_content[:300])
