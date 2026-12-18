
from vector_store import create_vector_store

vector_store = create_vector_store()

results = vector_store.get(
    where={"source": "Simhadri_CV.pdf"},
    include=["documents", "metadatas"]
)

print("\nResume Metadata Report")
print("=" * 60)

for i, metadata in enumerate(results["metadatas"], start=1):
    print(f"\nChunk {i}")
    print("Section:", metadata.get("section", "MISSING"))
    print("Source:", metadata.get("source", "MISSING"))
    print("Content:", results["documents"][i - 1][:200])

print("\nTotal Resume Chunks:", len(results["metadatas"]))
