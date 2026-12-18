
from vector_store import create_vector_store

vector_store = create_vector_store()

TEST_CASES = [
    {
        "original": "Which college did I graduate from?",
        "expanded": "College name institution education B.Tech"
    },
    {
        "original": "Where did I complete my B.Tech?",
        "expanded": "College institution degree education location"
    },
    {
        "original": "What is my college name?",
        "expanded": "College name institution education"
    }
]

EXPECTED = "Audisankara College of Engineering and Technology"


def evaluate_query(query, label):
    print("\n" + "-" * 60)
    print(label)
    print(f"Query: {query}")
    print("-" * 60)

    results = vector_store.similarity_search_with_score(
        query,
        k=3,
        filter={"source": "Simhadri_CV.pdf"}
    )

    for rank, (doc, score) in enumerate(results, start=1):
        found = EXPECTED.lower() in doc.page_content.lower()

        print(f"\nRank: {rank}")
        print(f"Distance: {score:.4f}")
        print(f"College found: {found}")
        print(doc.page_content[:300])


for test in TEST_CASES:
    print("\n" + "=" * 70)
    print("ORIGINAL QUERY TEST")
    print("=" * 70)

    evaluate_query(test["original"], "ORIGINAL")

    print("\n" + "=" * 70)
    print("EXPANDED QUERY TEST")
    print("=" * 70)

    evaluate_query(test["expanded"], "EXPANDED")
