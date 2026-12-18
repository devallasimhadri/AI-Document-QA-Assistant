
from embeddings import get_embedding_model

model = get_embedding_model()

text = "RAG combines retrieval and generation."

vector = model.embed_query(text)

print("Input text:", text)
print("Vector dimensions:", len(vector))
print("First 10 values:", vector[:10])
