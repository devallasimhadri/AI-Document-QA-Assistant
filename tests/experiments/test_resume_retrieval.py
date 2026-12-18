
from retriever import get_retriever

retriever = get_retriever()

questions = [
    "Which college did I graduate from?",
    "Where is my college located?",
    "When did I complete my degree?",
    "What is my educational qualification?"
]

for question in questions:

    print("\n" + "=" * 60)
    print("QUESTION:", question)

    documents = retriever.invoke(question)

    for index, document in enumerate(documents, start=1):

        print(f"\n--- Result {index} ---")
        print("Source:", document.metadata.get("source"))
        print("Page:", document.metadata.get("page"))
        print("Content:", document.page_content)
