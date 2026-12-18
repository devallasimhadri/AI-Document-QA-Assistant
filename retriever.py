from pathlib import Path

from langchain_chroma import Chroma
from embeddings import get_embedding_model


BASE_DIR = Path(__file__).resolve().parent
VECTORSTORE_PATH = BASE_DIR / "vectorstore"


def get_vector_store():

    embeddings = get_embedding_model()

    vector_store = Chroma(
        collection_name="document_collection",
        embedding_function=embeddings,
        persist_directory=str(VECTORSTORE_PATH)
    )

    return vector_store


def get_retriever(source=None, k=5):

    vector_store = get_vector_store()

    search_kwargs = {
        "k": k
    }

    if source:
        search_kwargs["filter"] = {
            "source": source
        }

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs=search_kwargs
    )

    return retriever