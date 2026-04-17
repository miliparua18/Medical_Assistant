import os
from langchain_community.vectorstores import Chroma
from RAG.embeddings import get_embedding_models

DB_PATH = "vectorstore/chroma_db"


def create_vectorestore(chunks):
    embeddings = get_embedding_models()

    os.makedirs(DB_PATH, exist_ok=True)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_PATH
    )

    vectorstore.persist()

    print(f"✅ Vector DB saved at: {os.path.abspath(DB_PATH)}")  

    return vectorstore


def load_vectorstore():
    embeddings = get_embedding_models()

    # Check DB folder exists
    if not os.path.exists(DB_PATH):
        raise FileNotFoundError(f"❌ Database folder not found at {os.path.abspath(DB_PATH)}")

    # Check DB not empty
    if len(os.listdir(DB_PATH)) == 0:
        raise ValueError("❌ Database folder is empty. Run create_dataset.py again.")

    print(f"✅ Loading DB from: {os.path.abspath(DB_PATH)}")

    vectorstore = Chroma(
        persist_directory=DB_PATH,
        embedding_function=embeddings
    )

    return vectorstore