
from vector_store import create_vector_store

vector_store = create_vector_store()

resume_data = vector_store.get(
    where={"source": "Simhadri_CV.pdf"},
    include=["documents", "metadatas"]
)

stale_ids = []

for chunk_id, metadata in zip(
    resume_data["ids"],
    resume_data["metadatas"]
):
    if not metadata.get("section"):
        stale_ids.append(chunk_id)

print("Resume chunks before cleanup:", len(resume_data["ids"]))
print("Stale chunks identified:", len(stale_ids))

if stale_ids:
    vector_store.delete(ids=stale_ids)
    print("Deleted stale chunks:", len(stale_ids))
else:
    print("No stale chunks found.")

# Verify cleanup
remaining = vector_store.get(
    where={"source": "Simhadri_CV.pdf"},
    include=["metadatas"]
)

print("\nResume chunks after cleanup:", len(remaining["ids"]))

missing_sections = [
    metadata for metadata in remaining["metadatas"]
    if not metadata.get("section")
]

print("Chunks missing section metadata:", len(missing_sections))
print("Cleanup verification complete.")
