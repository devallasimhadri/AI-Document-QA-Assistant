
from retriever import get_retriever

retriever = get_retriever()

question = "What is LCEL?"

documents = retriever.invoke(question)

print("\nQuestion:", question)
print("\nRetrieved Documents:")

for index, document in enumerate(documents, start=1):
    print(f"\n--- Result {index} ---")
    print("Source:", document.metadata.get("source"))
    print("Page:", document.metadata.get("page"))
    print("Content:", document.page_content)
