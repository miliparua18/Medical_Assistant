from langchain_text_splitters import RecursiveCharacterTextSplitter

def split_docs(documents):
    documents_splitting = RecursiveCharacterTextSplitter(
        chunk_size = 100,
        chunk_overlap = 50
    )
    return documents_splitting.split_documents(documents)