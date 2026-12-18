
from collections import Counter

from vector_store import create_vector_store

vector_store = create_vector_store()

collection_data = vector_store.get(
    include=["metadatas"]
)

metadatas = collection_data["metadatas"]

source_counts = Counter(
    metadata.get("source", "MISSING")
    for metadata in metadatas
)

print("\nChromaDB Source Report")
print("=" * 50)

for source, count in source_counts.items():
    print(f"{source}: {count} chunks")

print("=" * 50)
print("Total chunks:", len(metadatas))
