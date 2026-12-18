
from pathlib import Path

from langchain_chroma import Chroma

from embeddings import get_embedding_model


BASE_DIR = Path(__file__).resolve().parent
VECTORSTORE_PATH = BASE_DIR / "vectorstore"

COLLECTION_NAME = "document_collection"


def create_vector_store():
    """
    Connect to the existing ChromaDB collection.
    PDF indexing is handled separately in document_ingestion.py.
    """

    embeddings = get_embedding_model()

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(VECTORSTORE_PATH),
    )

    return vector_store


if __name__ == "__main__":
    vector_store = create_vector_store()

    print("Connected to ChromaDB successfully!")
    print("Collection:", COLLECTION_NAME)
    print("Stored chunks:", vector_store._collection.count())
