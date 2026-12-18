
from vector_store import create_vector_store

QUESTION = "Which college did I graduate from?"

vector_store = create_vector_store()

# ----------------------------------
# Test 1: Similarity Search
# ----------------------------------

print("\n" + "=" * 60)
print("SIMILARITY SEARCH | k=3")
print("=" * 60)

similarity_results = vector_store.similarity_search(
    QUESTION,
    k=3,
    filter={"source": "Simhadri_CV.pdf"}
)

for i, doc in enumerate(similarity_results, start=1):
    print(f"\nResult {i}")
    print("-" * 50)
    print(doc.page_content[:500])


# ----------------------------------
# Test 2: MMR Search
# ----------------------------------

print("\n" + "=" * 60)
print("MMR SEARCH | k=3 | fetch_k=10")
print("=" * 60)

mmr_results = vector_store.max_marginal_relevance_search(
    QUESTION,
    k=3,
    fetch_k=10,
    lambda_mult=0.5,
    filter={"source": "Simhadri_CV.pdf"}
)

for i, doc in enumerate(mmr_results, start=1):
    print(f"\nResult {i}")
    print("-" * 50)
    print(doc.page_content[:500])
