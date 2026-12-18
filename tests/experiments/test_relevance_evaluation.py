
from vector_store import create_vector_store

vector_store = create_vector_store()

TEST_CASES = [
    {
        "question": "What is the name of my college?",
        "expected": "Audisankara College of Engineering and Technology"
    },
    {
        "question": "Which college did I graduate from?",
        "expected": "Audisankara College of Engineering and Technology"
    },
    {
        "question": "Where did I complete my B.Tech education?",
        "expected": "Audisankara College of Engineering and Technology"
    },
    {
        "question": "Audisankara College of Engineering and Technology",
        "expected": "Audisankara College of Engineering and Technology"
    }
]

total_tests = len(TEST_CASES)
successful_tests = 0

for test in TEST_CASES:
    question = test["question"]
    expected = test["expected"]

    print("\n" + "=" * 70)
    print(f"QUESTION: {question}")
    print("=" * 70)

    results = vector_store.similarity_search_with_score(
        question,
        k=3,
        filter={"source": "Simhadri_CV.pdf"}
    )

    found = False

    for rank, (doc, score) in enumerate(results, start=1):
        content = doc.page_content

        contains_expected = expected.lower() in content.lower()

        if contains_expected:
            found = True

        print(f"\nRank: {rank}")
        print(f"Distance: {score:.4f}")
        print(f"Expected college found: {contains_expected}")
        print("-" * 50)
        print(content[:350])

    if found:
        successful_tests += 1
        print("\nTEST STATUS: PASS")
    else:
        print("\nTEST STATUS: FAIL")

print("\n" + "=" * 70)
print("FINAL RETRIEVAL EVALUATION")
print("=" * 70)
print(f"Total Questions: {total_tests}")
print(f"Successful Retrievals: {successful_tests}")
print(f"Failed Retrievals: {total_tests - successful_tests}")
print(f"Recall@3: {successful_tests / total_tests:.2%}")
