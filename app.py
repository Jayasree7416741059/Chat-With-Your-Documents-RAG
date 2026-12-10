import streamlit as st
import chromadb
from google import genai
from pypdf import PdfReader
import hashlib

st.set_page_config(page_title="Chat With Your Documents", page_icon="📚", layout="wide")
st.title("📚 Chat With Your Documents")
st.caption("A simple Retrieval-Augmented Generation (RAG) application")

api_key = st.sidebar.text_input("Enter your Gemini API key", type="password")
uploaded_file = st.file_uploader("Upload a PDF document", type=["pdf"])

def split_text(text, chunk_size=800, overlap=150):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        part = words[start:start + chunk_size]
        if part:
            chunks.append(" ".join(part))
        start += chunk_size - overlap
    return chunks

def get_embedding(client, text):
    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text
    )
    return result.embeddings[0].values

if uploaded_file and api_key:
    try:
        client = genai.Client(api_key=api_key)
        pdf = PdfReader(uploaded_file)
        full_text = "\n".join(page.extract_text() or "" for page in pdf.pages)

        if not full_text.strip():
            st.error("No readable text found. Please upload a text-based PDF.")
            st.stop()

        file_id = hashlib.md5(uploaded_file.getvalue()).hexdigest()
        db = chromadb.PersistentClient(path="./chroma_db")
        collection_name = "document_" + file_id[:20]

        if st.button("Process Document"):
            try:
                db.delete_collection(collection_name)
            except Exception:
                pass
            collection = db.create_collection(collection_name)
            chunks = split_text(full_text)
            progress = st.progress(0)
            for i, chunk in enumerate(chunks):
                vector = get_embedding(client, chunk)
                collection.add(
                    ids=[f"chunk_{i}"],
                    documents=[chunk],
                    embeddings=[vector]
                )
                progress.progress((i + 1) / len(chunks))
            st.session_state["collection_name"] = collection_name
            st.session_state["file_id"] = file_id
            st.success(f"Document processed! Created {len(chunks)} text chunks.")

        if st.session_state.get("collection_name") == collection_name:
            st.divider()
            question = st.text_input("Ask a question about your PDF")
            if st.button("Get Answer") and question.strip():
                collection = db.get_collection(collection_name)
                query_vector = get_embedding(client, question)
                results = collection.query(
                    query_embeddings=[query_vector],
                    n_results=3
                )
                context = "\n\n".join(results["documents"][0])
                prompt = f"""Answer the question using ONLY the context below.
If the answer is not present in the context, say: 'The document does not contain this information.'

CONTEXT:
{context}

QUESTION:
{question}
"""
                response = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=prompt
                )
                st.subheader("Answer")
                st.write(response.text)
                with st.expander("View retrieved context"):
                    st.write(context)

    except Exception as e:
        st.error(f"Error: {e}")
        st.info("Check your API key and internet connection. Use a text-based PDF.")
elif uploaded_file and not api_key:
    st.info("Enter your Gemini API key in the left sidebar to continue.")
else:
    st.info("Upload a PDF and enter your Gemini API key to get started.")

st.sidebar.markdown("---")
st.sidebar.markdown("**RAG Flow**")
st.sidebar.write("PDF → Text Chunking → Embeddings → ChromaDB → Retrieval → Gemini → Answer")
