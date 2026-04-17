from langchain_community.document_loaders import PyPDFLoader


def load_medical_pdf():
    loader = PyPDFLoader(r'D:\MEDICAL_CHATBOT\data\medical_dataset.pdf')

    docs = loader.load()
    return docs