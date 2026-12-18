
from retriever import get_vector_store


vector_store = get_vector_store()

# Only the four records identified in our diagnostic.
target_ids = [
    "8d2456dd-cd89-4f52-a687-c255e558c8e2",
    "c6da26ee-2908-4c1a-a0a9-a455ab400496",
    "sample_pdf_chunk_0",
    "sample_pdf_chunk_1"
]

expected_content = {
    "8d2456dd-cd89-4f52-a687-c255e558c8e2":
        "RAG stands for Retrieval-Augmented Generation.",

    "c6da26ee-2908-4c1a-a0a9-a455ab400496":
        "LangChain helps developers build LLM applications.",

    "sample_pdf_chunk_0":
        "RAG stands for Retrieval-Augmented Generation.",

    "sample_pdf_chunk_1":
        "LangChain helps developers build LLM applications."
}

# Inspect records before deletion
data = vector_store.get(
    ids=target_ids,
    include=["documents", "metadatas"]
)

ids_to_delete = []

print("\n========== CLEANUP PREVIEW ==========")

for record_id, document, metadata in zip(
    data["ids"],
    data["documents"],
    data["metadatas"]
):
    expected = expected_content[record_id]

    if metadata is not None:
        raise RuntimeError(
            f"Safety check failed: {record_id} has metadata."
        )

    if expected not in document:
        raise RuntimeError(
            f"Safety check failed: unexpected content in {record_id}."
        )

    print("ID:", record_id)
    print("Metadata:", metadata)
    print("Content:", document[:100])
    print("-" * 40)

    ids_to_delete.append(record_id)


if not ids_to_delete:
    print("No matching records found.")
else:
    confirmation = input(
        "\nType DELETE to remove only these four records: "
    )

    if confirmation == "DELETE":

        vector_store.delete(ids=ids_to_delete)

        print("\nCleanup completed!")
        print("Deleted records:", len(ids_to_delete))

    else:
        print("\nCleanup cancelled. No records deleted.")
