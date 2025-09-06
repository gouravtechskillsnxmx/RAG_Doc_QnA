# rag_app.py
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import Chroma
from langchain.chat_models import ChatOpenAI
from langchain.chains import ConversationalRetrievalChain
import os

CHROMA_DIR = "chroma_db"  # persistent local folder

def index_pdf(pdf_path, collection_name="docs"):
    # 1) Load
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()  # list of Document objects with .page_content and metadata (page)

    # 2) Split
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)

    # 3) Embeddings & persist to Chroma
    embeddings = OpenAIEmbeddings()  # uses OPENAI_API_KEY
    vectordb = Chroma.from_documents(chunks, embeddings, collection_name=collection_name, persist_directory=CHROMA_DIR)
    vectordb.persist()
    return vectordb

def build_qa_chain(collection_name="docs", model_name="gpt-4o-mini"):
    # LLM + Vector DB
    llm = ChatOpenAI(model=model_name, temperature=0.0)  # deterministic, set temperature as needed
    embeddings = OpenAIEmbeddings()
    vectordb = Chroma(persist_directory=CHROMA_DIR, collection_name=collection_name, embedding_function=embeddings)
    retriever = vectordb.as_retriever(search_type="mmr", search_kwargs={"k": 6})  # MMR or cosine
    qa_chain = ConversationalRetrievalChain.from_llm(llm, retriever, return_source_documents=True)
    return qa_chain

# Example usage:
if __name__ == "__main__":
    import sys
    path = sys.argv[1]  # path to PDF
    print("Indexing...", path)
    index_pdf(path, collection_name="mydocs")
    chain = build_qa_chain("mydocs", model_name="gpt-4o-mini")
    chat_history = []
    while True:
        q = input("Question (or exit): ")
        if q.strip().lower() in ("exit", "quit"):
            break
        resp = chain({"question": q, "chat_history": chat_history})
        answer = resp["answer"]
        sources = resp["source_documents"]  # list of Document
        print("Answer:", answer)
        print("--- SOURCES ---")
        for s in sources:
            meta = s.metadata
            snippet = s.page_content[:300].replace("\n", " ")
            print(f"Source page: {meta.get('page', 'unknown')} | text fragment: {snippet}")
        chat_history.append((q, answer))
