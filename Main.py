import streamlit as st
import os
from dotenv import load_dotenv
from RAG.vectorStore import load_vectorstore
from RAG.retriever import get_retriever
from RAG.Chain import get_medical_chain

load_dotenv()

st.set_page_config(page_title="Medical RAG Bot", page_icon="⚕️")
st.title("⚕️ Medical Information Assistant")

DB_PATH = "vectorstore/chroma_db"

if not os.path.exists(DB_PATH) or len(os.listdir(DB_PATH)) == 0:
    st.warning(f"⚠️ Looking for DB at: {os.path.abspath(DB_PATH)}")
    st.error("❌ Database not found or empty. Run 'python create_dataset.py'")
    st.stop()

try:
    vectorstore = load_vectorstore()
    retriever = get_retriever(vectorstore)
    chain = get_medical_chain(retriever)

    st.success("✅ Medical database loaded successfully")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        st.chat_message(msg["role"]).write(msg["content"])

    if prompt := st.chat_input("Ask a medical question..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        st.chat_message("user").write(prompt)

        with st.spinner("Searching medical records..."):
            response = chain.invoke(prompt)

            if isinstance(response, dict):
                response = response.get("output", str(response))

        st.session_state.messages.append({"role": "assistant", "content": response})
        st.chat_message("assistant").write(response)

except Exception as e:
    st.error(f"❌ Actual Error: {e}")
    st.info("👉 Check API key, embeddings, or model setup.")