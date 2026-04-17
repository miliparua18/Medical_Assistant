import os
from dotenv import load_dotenv
from RAG.Loader import load_medical_pdf
from RAG.splitter import split_docs
from RAG.vectorStore import create_vectorestore

load_dotenv()

DATA_PATH = "data"
PDF_PATH = os.path.join(DATA_PATH, "medical_dataset.pdf")

def main():
    # Step 1: Check data folder
    if not os.path.exists(DATA_PATH):
        os.makedirs(DATA_PATH)
        print(" 'data' folder created. Please put your PDF inside it.")
        return

    # Step 2: Check PDF exists 
    if not os.path.exists(PDF_PATH):
        print(f"❌ PDF not found at: {PDF_PATH}")
        return

    print("⏳ Loading medical PDF...")
    docs = load_medical_pdf()

    if not docs:
        print("❌ No documents loaded. Check your PDF content.")
        return

    print(f"📄 Loaded {len(docs)} pages")

    print("⏳ Splitting into chunks...")
    chunks = split_docs(docs)
    print(f"✂️ Created {len(chunks)} chunks")

    print("⏳ Creating Vector Store (Chroma)...")
    create_vectorestore(chunks)

    print("✅ Success! Your medical library is ready.")
    print("👉 Now run: streamlit run app.py")

if __name__ == "__main__":
    main()