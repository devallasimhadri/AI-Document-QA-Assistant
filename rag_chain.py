
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from retriever import get_retriever


# --------------------------------------------------
# Load environment variables
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR.parent / ".env")


# --------------------------------------------------
# Create RAG Chain
# --------------------------------------------------

def create_rag_chain():

    model_name = os.getenv("GROQ_MODEL")

    if not model_name:
        raise ValueError("GROQ_MODEL is missing from .env")

    # Initialize LLM
    llm = ChatGroq(
        model=model_name,
        temperature=0
    )

    # Initialize retriever
    retriever = get_retriever()

    # --------------------------------------------------
    # Prompt to understand follow-up questions
    # --------------------------------------------------

    contextualize_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
You are a question contextualization assistant.

Your task is to rewrite the user's latest question
as a standalone question using the conversation history.

RULES:

1. Preserve the original meaning of the question.
2. Use conversation history only to resolve references
   such as "it", "that", "this topic", or follow-up questions.
3. Do not answer the question.
4. Do not add new information.
5. If the question is already standalone,
   return it unchanged.
6. Return only the rewritten question.
"""
        ),
        (
            "human",
            """
Conversation history:
{chat_history}

Latest question:
{question}
"""
        )
    ])

    question_rewriter = (
        contextualize_prompt
        | llm
        | StrOutputParser()
    )

    # --------------------------------------------------
    # Prompt to generate grounded answers
    # --------------------------------------------------

    answer_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
You are an AI Document Question-Answering Assistant.

Your purpose is to help users understand information
from their uploaded PDF documents.

You must provide clear, accurate, detailed,
and well-structured answers based strictly
on the retrieved document context.

ANSWERING RULES:

1. DOCUMENT-GROUNDED ANSWERS

- Answer using ONLY the retrieved context.
- Do not invent facts, definitions, code, examples,
  or information that is not supported by the context.
- Use conversation history only to understand
  references and follow-up questions.
- Do not use conversation history as a source
  of factual answers.
- If the answer is not available in the retrieved
  context, say:

  "The answer is not available in the document."

2. CLEAR EXPLANATIONS

- Explain concepts in simple and understandable language.
- Avoid overly short or incomplete answers.
- Include important details available in the document.
- Explain technical terms when the context provides
  enough information to do so.

3. PYTHON PROGRAMMING QUESTIONS

When the question is about Python or programming:

- Explain the concept clearly.
- Include syntax when available in the retrieved context.
- Include relevant Python code examples when available.
- Use Markdown code blocks for code.
- Explain the code and its output when the context
  provides that information.
- Do not create unsupported code examples.

4. COMPARISON QUESTIONS

For questions such as:

"What is the difference between break and continue?"

- Explain each concept separately.
- Describe the main difference.
- Include examples for each concept when examples
  are available in the retrieved context.
- Use a comparison table when appropriate.

5. MULTIPLE QUESTIONS

If the user asks multiple questions in one message:

- Answer each question separately.
- Use numbered headings.
- Do not skip any question.
- For each question, provide a clear explanation.
- Include relevant examples when supported by context.
- If one answer is missing, clearly state that it
  is unavailable without skipping other answers.

6. EXAMPLES AND CODE FORMATTING

- Prefer examples that exist in the retrieved document.
- Do not omit relevant examples when they are available.
- Format Python code using fenced Markdown code blocks.
- Format important keywords using inline code.
- Keep examples readable and properly structured.

7. ANSWER STRUCTURE

Use this structure when appropriate:

### Concept

Explain the concept.

### Explanation

Describe how it works.

### Example

Provide a document-supported example.

### Output

Show the output if it is available in the context.

### Summary

Provide a short summary of the key idea.

Do not force every section into every answer.
Use a natural structure suitable for the question.

Retrieved context:
{context}

Conversation history:
{chat_history}
"""
        ),
        ("human", "{question}")
    ])

    answer_chain = (
        answer_prompt
        | llm
        | StrOutputParser()
    )

    return retriever, question_rewriter, answer_chain


# --------------------------------------------------
# Ask Question
# --------------------------------------------------

def ask_question(question: str, chat_history=None):

    if chat_history is None:
        chat_history = []

    retriever, question_rewriter, answer_chain = create_rag_chain()

    # Convert previous conversation into readable history
    history_text = "\n".join(
        f"{message['role']}: {message['content']}"
        for message in chat_history
    )

    # --------------------------------------------------
    # Step 1: Rewrite question if necessary
    # --------------------------------------------------

    if history_text.strip():

        search_question = question_rewriter.invoke({
            "chat_history": history_text,
            "question": question
        })

    else:
        search_question = question

    print("\nStandalone search question:", search_question)

    # --------------------------------------------------
    # Step 2: Retrieve relevant documents
    # --------------------------------------------------

    documents = retriever.invoke(search_question)

    # --------------------------------------------------
    # Step 3: Prepare retrieved context
    # --------------------------------------------------

    context = "\n\n".join(
        document.page_content
        for document in documents
    )

    # --------------------------------------------------
    # Step 4: Generate answer
    # --------------------------------------------------

    answer = answer_chain.invoke({
        "context": context,
        "chat_history": history_text,
        "question": question
    })

    # --------------------------------------------------
    # Step 5: Return answer and source documents
    # --------------------------------------------------

    return answer, documents
