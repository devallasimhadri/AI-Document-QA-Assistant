# AI Document Q&A Assistant

A Retrieval-Augmented Generation (RAG) application that lets users upload or select PDF documents, ask questions about their contents, and receive grounded answers with source references.

## Features

- Upload PDF documents through the Streamlit interface.
- Select and process PDFs already stored in the `documents/` folder.
- Extract PDF text and split it into chunks for retrieval.
- Generate embeddings with HuggingFace sentence-transformer models.
- Store and retrieve document chunks using ChromaDB.
- Generate answers with a Groq-hosted language model through LangChain.
- Use retrieved document context to help keep answers grounded in the source.
- Display source filenames and page references with answers.
- Support follow-up questions using conversation context.
- Persist chat messages and source details in SQLite.
- Maintain an indexing manifest for the Streamlit document list.

## Technology Stack

- Python
- Streamlit
- LangChain
- Groq LLM API
- HuggingFace Sentence Transformers / embeddings
- ChromaDB
- PyPDF
- SQLite
- python-dotenv

## Project Structure

```text
langchain_document_qa/
├── app.py
├── chat_history.py
├── document_ingestion.py
├── document_loader.py
├── embeddings.py
├── rag_chain.py
├── retriever.py
├── text_splitter.py
├── vector_store.py
├── documents/
│   └── indexed_documents.json
├── scripts/
│   └── maintenance and inspection scripts
├── tests/
│   ├── test_chat_history.py
│   ├── test_embeddings.py
│   ├── test_final_rag.py
│   ├── test_loader.py
│   ├── test_rag.py
│   ├── test_retriever.py
│   ├── test_splitter.py
│   └── experiments/
└── vectorstore/
    └── persistent ChromaDB data
```

Some files and folders may vary depending on your local setup.

## Prerequisites

- Python 3.10+ (the project was developed with Python 3.12)
- A Groq API key
- Internet access for the Groq API and initial model downloads

## Setup

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd langchain_document_qa
```

### 2. Create and activate a virtual environment

Windows CMD:

```cmd
python -m venv .venv
.venv\Scripts\activate
```

PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the location expected by `rag_chain.py`. In the current project setup, the app loads it from the parent directory of the project folder.

Example:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Never commit your real `.env` file or API key. If you change the environment variable name, update the application code accordingly.

### 5. Run the application

From the project root:

```bash
streamlit run app.py
```

Streamlit will print a local URL in the terminal, usually `http://localhost:8501`.

## How to Use

1. Start the Streamlit app.
2. Upload a PDF in the sidebar, or choose an existing PDF from the **Select Existing PDF** dropdown.
3. Click the relevant **Process PDF** button to extract, chunk, embed, and index the document.
4. Wait for the indexing success message.
5. Ask a question about the processed document in the chat input.
6. Review the answer and expand **View Sources** to see source file and page references.
7. Ask a follow-up question in the same chat to use the conversation context.
8. Reuse the Chat ID to reopen a saved conversation, or start a new chat.

## Testing

The repository contains test scripts for document loading, embeddings, splitting, retrieval, RAG, and chat history, along with experimental retrieval evaluations.

Run an individual test from the project root, for example:

```bash
python tests/test_loader.py
python tests/test_splitter.py
python tests/test_retriever.py
python tests/test_chat_history.py
python tests/test_final_rag.py
```

If a test imports project modules and Python cannot resolve them after moving files into `tests/`, run it as a module where supported or adjust its import/path setup. Confirm each test works in your environment before relying on its result.

## Data and Privacy Notes

- Keep API keys and credentials out of source control.
- PDFs in `documents/` may contain private information. Do not commit personal or confidential documents.
- The persistent ChromaDB database and SQLite chat history are local application data and may contain document-derived content or user questions.
- Configure `.gitignore` to exclude private PDFs, `.env`, virtual environments, local databases, and vector-store files as appropriate.
- Answers are generated from retrieved text and may still be incomplete or incorrect. Verify important information against the cited source document.

## Current Limitations

- PDF text extraction may not work well for scanned PDFs that require OCR.
- Answer quality depends on PDF text quality, chunking, retrieval, and the selected LLM.
- The local vector database and chat history are not automatically shared between machines.
- This is a learning/demo project; review security, access control, and deployment configuration before hosting it publicly.

## Future Improvements

- Add OCR support for scanned PDFs.
- Add document-level filtering and clearer indexing status checks.
- Add automated tests and CI workflows.
- Add configurable retrieval settings and answer-quality evaluation.
- Add deployment guidance and stronger error reporting.

## Author

**Devalla Simhadri**

AI / Generative AI learning project.
