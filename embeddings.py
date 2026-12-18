
from langchain_huggingface import HuggingFaceEmbeddings


def get_embedding_model():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return embeddings


if __name__ == "__main__":
    model = get_embedding_model()

    text = "RAG combines retrieval and generation."

    vector = model.embed_query(text)

    print("Embedding vector:")
    print(vector)

    print("\nVector dimensions:", len(vector))
