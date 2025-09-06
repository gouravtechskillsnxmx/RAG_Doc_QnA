"""
Streamlit app for simple RAG QA with Chroma. Includes filename -> chromadb-safe collection name sanitizer.
Drop this file into your project and run:
    streamlit run app_streamlit.py

Requirements (pip):
    streamlit
    langchain
    chromadb
    langchain-community (for chroma vectorstore wrapper)
    PyPDF2
    sentence-transformers (optional fallback)
    openai (if using OpenAIEmbeddings)
"""

import os
import re
import time
import uuid
import tempfile
import traceback

import streamlit as st

from typing import List

# Text processing + embeddings + vectorstore
try:
    from PyPDF2 import PdfReader
except Exception:
    PdfReader = None

try:
    # LangChain imports
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    from langchain.embeddings import OpenAIEmbeddings
    from langchain.embeddings import HuggingFaceEmbeddings
    from langchain.chains import RetrievalQA
    from langchain.chat_models import ChatOpenAI
    from langchain_community.vectorstores import chroma as chroma_wrapper
    # The community chroma wrapper expects to call Chroma from it:
    from langchain_community.vectorstores.chroma import Chroma
except Exception as e:
    st.warning("Warning: some langchain imports failed — make sure required packages are installed.")
    # We'll still continue so the error is shown later when used
    RecursiveCharacterTextSplitter = None
    OpenAIEmbeddings = None
    HuggingFaceEmbeddings = None
    RetrievalQA = None
    ChatOpenAI = None
    Chroma = None

# ---------------------------
# Configuration (edit if needed)
# ---------------------------
CHROMA_PERSIST_DIR = os.getenv("CHROMA_DIR", "chroma_db")
UPLOAD_DIR = os.getenv("UPLOAD_DIR", "uploads")
os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

# ---------------------------
# Helper functions
# ---------------------------
def sanitize_collection_name(name: str, prefix: str = "col", add_unique_suffix: bool = True) -> str:
    """
    Return a Chromadb-safe collection name:
      - remove file extension if present
      - replace disallowed chars with underscore
      - ensure it starts and ends with an alphanumeric char
      - enforce minimum length of 3 (pad with prefix if needed)
      - truncate to 512 chars
      - option to append a short unique suffix to avoid collisions
    Allowed character set per Chromadb: [A-Za-z0-9._-], must start and end with alphanumeric.
    """
    if not name:
        raise ValueError("Empty name passed to sanitize_collection_name")

    # If it's a filename, drop extension
    base, _ = os.path.splitext(name)
    name = base if base else name

    # Convert spaces and disallowed characters to underscore
    name = re.sub(r'[^A-Za-z0-9._-]+', '_', name)

    # Remove leading/trailing non-alphanumeric characters (Chromadb requires start/end alnum)
    name = re.sub(r'^[^A-Za-z0-9]+', '', name)
    name = re.sub(r'[^A-Za-z0-9]+$', '', name)

    # If empty or too short, pad with prefix
    if len(name) < 3:
        name = f"{prefix}_{name}" if name else f"{prefix}_1"

    # Optionally append unique suffix to avoid collision (timestamp + short uuid)
    if add_unique_suffix:
        ts = int(time.time())
        short = uuid.uuid4().hex[:6]
        name = f"{name}_{ts}_{short}"

    # Truncate to 512 chars max (Chromadb limit)
    if len(name) > 512:
        name = name[:512]

    return name

def save_uploaded_file(uploaded_file, target_dir=UPLOAD_DIR) -> str:
    """
    Save an uploaded file (streamlit) to disk and return the path.
    """
    os.makedirs(target_dir, exist_ok=True)
    sanitized_filename = re.sub(r'[^A-Za-z0-9._-]+', '_', uploaded_file.name)
    dest_path = os.path.join(target_dir, sanitized_filename)
    with open(dest_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return dest_path

def extract_text_from_pdf(path: str) -> str:
    """
    Extract text from PDF using PyPDF2. If PyPDF2 is unavailable, raise
    """
    if PdfReader is None:
        raise RuntimeError("PyPDF2 is not installed. Install with: pip install PyPDF2")
    reader = PdfReader(path)
    texts = []
    for page in reader.pages:
        try:
            page_text = page.extract_text()
        except Exception:
            page_text = None
        if page_text:
            texts.append(page_text)
    return "\n".join(texts)

def load_text_from_file(path: str) -> str:
    """
    Try to load text from file: handle .pdf specially, otherwise read as text.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return extract_text_from_pdf(path)
    else:
        # assume plain text
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

def get_embedding_function():
    """
    Return an embeddings object suitable for Chroma. Prefer OpenAI if OPENAI_API_KEY set,
    otherwise use a local HuggingFace model (requires sentence-transformers).
    """
    # Try OpenAIEmbeddings if key present
    if OpenAIEmbeddings is not None and os.getenv("OPENAI_API_KEY"):
        return OpenAIEmbeddings()  # uses OPENAI_API_KEY env var
    # Fallback to local model
    try:
        if HuggingFaceEmbeddings is not None:
            # this wrapper uses huggingface model
            return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    except Exception:
        pass
    raise RuntimeError("No embeddings available. Set OPENAI_API_KEY for OpenAIEmbeddings or install sentence-transformers and langchain HuggingFace embeddings.")

def create_or_load_chroma(texts: List[str], collection_name: str, persist_dir: str = CHROMA_PERSIST_DIR, embedding_fn=None):
    """
    Create a Chroma vectorstore for given texts and return it.
    """
    if embedding_fn is None:
        embedding_fn = get_embedding_function()

    # Use a text splitter to create documents
    if RecursiveCharacterTextSplitter is None:
        raise RuntimeError("langchain.text_splitter.RecursiveCharacterTextSplitter not available. Install langchain.")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    docs = splitter.split_text("\n\n".join(texts))

    # Build Chroma vectorstore
    vectordb = Chroma(
        persist_directory=persist_dir,
        collection_name=collection_name,
        embedding_function=embedding_fn
    )
    # If empty collection or not created with docs, we add (this works for local chroma)
    # We'll try upserting documents using the vectordb API:
    try:
        # Some langchain-chroma wrappers accept .add_texts or .add_documents
        if hasattr(vectordb, "add_texts"):
            vectordb.add_texts(docs)
        elif hasattr(vectordb, "add_documents"):
            # wrap docs into Document objects if required (langchain Document)
            from langchain.schema import Document
            vectordb.add_documents([Document(page_content=d) for d in docs])
        else:
            # fallback: try to use low-level client
            raise RuntimeError("Chroma vectorstore wrapper does not support adding texts in this environment.")
        # persist if available
        if hasattr(vectordb, "persist"):
            try:
                vectordb.persist()
            except Exception:
                pass
    except Exception as e:
        # If adding texts fails because collection exists with incompatible name, raise so user sees the error
        raise

    return vectordb

def build_qa_chain(vectordb, llm_temperature: float = 0.0):
    """
    Build a RetrievalQA chain using ChatOpenAI.
    """
    if ChatOpenAI is None or RetrievalQA is None:
        raise RuntimeError("Missing ChatOpenAI or RetrievalQA. Ensure langchain is installed.")
    # LLM — will use OpenAI if API key present
    llm = ChatOpenAI(temperature=llm_temperature)
    qa = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=vectordb.as_retriever())
    return qa

# ---------------------------
# Streamlit UI
# ---------------------------
st.set_page_config(page_title="RAG QA (Chroma) — Safe Collection Names", layout="centered")
st.title("RAG QA (Chroma) — Safe collection names")

st.markdown(
    """
    Upload a PDF or text file. The app will:
    - sanitize the file name to a Chromadb-safe collection name,
    - create a Chroma collection (persisted under `CHROMA_DIR`),
    - embed the text and let you ask questions.
    """
)

uploaded_file = st.file_uploader("Upload a PDF or .txt file", type=["pdf", "txt"], accept_multiple_files=False)

if uploaded_file is None:
    st.info("Upload a file to begin. (You can set OPENAI_API_KEY env var to use OpenAI embeddings.)")
else:
    try:
        saved_path = save_uploaded_file(uploaded_file)
        st.success(f"Saved uploaded file to `{saved_path}`")

        # Sanitize collection name
        raw_name = uploaded_file.name
        # Add a shorter unique suffix if you'd prefer deterministic names change add_unique_suffix=False
        collection_name = sanitize_collection_name(raw_name, prefix="gourav", add_unique_suffix=True)
        st.write("Using Chroma collection name:", collection_name)

        # Extract text
        with st.spinner("Extracting text from file..."):
            text = load_text_from_file(saved_path)
        if not text or text.strip() == "":
            st.error("No text could be extracted from the uploaded file.")
        else:
            st.success("Extracted text from file (truncated preview):")
            st.code(text[:1000] + ("\n\n... (truncated)" if len(text) > 1000 else ""))

            # Choose embedding backend (info)
            st.write("Embedding backend:")
            if os.getenv("OPENAI_API_KEY"):
                st.write("- OpenAIEmbeddings via OPENAI_API_KEY")
            else:
                st.write("- No OPENAI_API_KEY detected. Will try sentence-transformers (local)")

            # Build or load Chroma
            with st.spinner("Creating or loading Chroma collection and indexing... (this may take a while)"):
                embedding_fn = get_embedding_function()
                vectordb = create_or_load_chroma([text], collection_name=collection_name, persist_dir=CHROMA_PERSIST_DIR, embedding_fn=embedding_fn)
            st.success("Chroma collection ready.")

            # Build QA chain
            qa = build_qa_chain(vectordb)

            # Ask questions
            st.markdown("### Ask questions about the uploaded document")
            query = st.text_input("Enter your question")
            if st.button("Ask") and query:
                with st.spinner("Running retrieval + LLM..."):
                    try:
                        answer = qa.run(query)
                        st.write("**Answer:**")
                        st.write(answer)
                    except Exception as e:
                        st.error("Error during QA run:")
                        st.error(str(e))
                        st.exception(traceback.format_exc())

    except Exception as e:
        st.error("An error occurred:")
        st.error(str(e))
        st.exception(traceback.format_exc())

# Footer / helper notes
st.markdown(
    """
    **Notes / Troubleshooting**
    - If you previously created a Chroma collection with a bad name, you can delete its folder inside the `chroma_db` directory (or change `CHROMA_DIR`).
    - If you see `chromadb.errors.InvalidArgumentError` again, the displayed collection name (printed above) will show exactly what was passed — use that to debug.
    - To use OpenAI embeddings set the `OPENAI_API_KEY` environment variable before launching Streamlit.
    """
)
