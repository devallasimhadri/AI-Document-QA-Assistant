
from rag_chain import ask_question

questions = [
    "Which college did I graduate from?",
    "Where is my college located?",
    "When did I complete my degree?",
    "What is my educational qualification?"
]

for question in questions:

    print("\n" + "=" * 60)
    print("QUESTION:", question)

    answer, documents = ask_question(question)

    print("\nRETRIEVED CONTEXT:")

    for document in documents:
        if document.metadata.get("source") == "Simhadri_CV.pdf":
            print(document.page_content)

    print("\nAI GENERATED ANSWER:")
    print(answer)
