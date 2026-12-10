# Chat With Your Documents – RAG Application

A beginner-friendly Retrieval-Augmented Generation (RAG) project. Upload a PDF, split it into chunks, create Gemini embeddings, store vectors in ChromaDB, retrieve relevant chunks, and ask Gemini to answer using the retrieved context.

## Features
- PDF upload and text extraction
- Text chunking with overlap
- Gemini text embeddings (`gemini-embedding-001`)
- ChromaDB vector storage and similarity retrieval
- Gemini-powered question answering
- Retrieved context display

## Setup (Windows)

Use Python 3.11 or 3.12 for the smoothest package compatibility.

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Enter your Gemini API key in the app's left sidebar. Upload a text-based PDF, click **Process Document**, then ask a question.

## RAG Workflow
1. Document: Upload a PDF.
2. Chunking: Split the document into smaller text sections.
3. Embeddings: Convert each chunk into a numerical vector using Gemini.
4. Vector Database: Store vectors and text in ChromaDB.
5. Retrieval: Convert the question into a vector and retrieve the 3 most relevant chunks.
6. Generation: Send retrieved context and question to Gemini.
7. Answer: Display an answer grounded in the document.

## Important
- Do not upload your API key to GitHub.
- This starter version supports text-based PDFs. Scanned PDFs need OCR.
- The first document processing may take a little time because each chunk is embedded separately.
