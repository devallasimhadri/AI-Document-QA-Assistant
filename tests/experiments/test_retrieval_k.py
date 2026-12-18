from vector_store import create_vector_store

QUESTION = "Which college did I graduate from?"

vector_store = create_vector_store()

for k in [3, 5, 10]:
    print("\n" + "=" * 60)
    print(f"RETRIEVAL TEST: k={k}")
    print("=" * 60)

    results = vector_store.similarity_search_with_score(
        QUESTION,
        k=k,
        filter={"source": "Simhadri_CV.pdf"}
    )

    for i, (doc, score) in enumerate(results, start=1):
        print(f"\nResult {i} | Distance: {score:.4f}")
        print(f"Source: {doc.metadata.get('source')}")
        print(f"Page: {doc.metadata.get('page')}")
        print("-" * 50)
        print(doc.page_content[:500])