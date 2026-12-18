from rag_chain import ask_question


questions = [
    "What was my internship role?",
    "Where did I complete my internship?",
    "Which college did I graduate from?",
    "Which database technologies do I know?",
    "What is my Online Bookstore project?",
    "What certifications do I have?",
    "What was my internship salary?",
]


for question in questions:

    print("\n" + "=" * 70)
    print("QUESTION:", question)

    answer, documents = ask_question(question)

    print("\nANSWER:")
    print(answer)

    print("\nRETRIEVED DOCUMENTS:")
    for i, document in enumerate(documents, start=1):
        print(f"\nRank {i}")
        print("Source:", document.metadata.get("source"))
        print("Section:", document.metadata.get("section"))
        print("Content:", document.page_content[:300])

    print("=" * 70)