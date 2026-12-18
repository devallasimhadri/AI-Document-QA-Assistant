from retriever import get_vector_store


def inspect_resume_chunks():

    vector_store = get_vector_store()

    records = vector_store.get(
        where={"source": "Simhadri_CV.pdf"},
        include=["documents", "metadatas"]
    )

    print("Total Resume Chunks:", len(records["documents"]))
    print("=" * 60)

    for index, content in enumerate(records["documents"], start=1):

        print(f"\nChunk {index}")
        print("-" * 40)
        print(content)

        if "college" in content.lower() or "audisankara" in content.lower():
            print("\n*** COLLEGE INFORMATION FOUND IN THIS CHUNK ***")


if __name__ == "__main__":
    inspect_resume_chunks()