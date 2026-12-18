
from rag_chain import ask_question

question = "What is LCEL?"

answer, documents = ask_question(question)

print("\nQuestion:", question)

print("\nFinal Answer:")
print(answer)

print("\nSource Documents:")

for index, document in enumerate(documents, start=1):
    print(f"\n--- Source {index} ---")
    print("File:", document.metadata.get("source"))
    print("Page:", document.metadata.get("page"))
    print("Content:", document.page_content)
