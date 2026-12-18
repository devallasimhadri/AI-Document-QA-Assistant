
from collections import defaultdict

from retriever import get_vector_store


vector_store = get_vector_store()

# Get all stored records
data = vector_store.get(
    include=["documents", "metadatas"]
)

ids = data["ids"]
documents = data["documents"]
metadatas = data["metadatas"]

print("\n========== VECTOR STORE SUMMARY ==========")

print("Total records:", len(ids))

print(
    "Collection metadata:",
    vector_store._collection.metadata
)

# Find records with missing metadata
missing_metadata = []

for record_id, document, metadata in zip(
    ids, documents, metadatas
):
    if not metadata or not metadata.get("source"):
        missing_metadata.append(
            (record_id, document, metadata)
        )

print("\n========== MISSING METADATA ==========")

print("Records without source:", len(missing_metadata))

for record_id, document, metadata in missing_metadata:
    print("\nID:", record_id)
    print("Metadata:", metadata)
    print("Content:", document[:200])

# Find exact duplicate content
content_groups = defaultdict(list)

for record_id, document, metadata in zip(
    ids, documents, metadatas
):
    content_groups[document.strip()].append(
        (record_id, metadata)
    )

duplicates = {
    content: records
    for content, records in content_groups.items()
    if content and len(records) > 1
}

print("\n========== DUPLICATE CONTENT ==========")

print("Duplicate groups:", len(duplicates))

for content, records in duplicates.items():
    print("\nContent:", content[:200])
    print("Occurrences:", len(records))

    for record_id, metadata in records:
        print("ID:", record_id, "| Metadata:", metadata)
