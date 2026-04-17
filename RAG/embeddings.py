from langchain_huggingface import HuggingFaceEmbeddings
import os

def get_embedding_models():
    os.environ["HF_HUB_OFFLINE"] = "1"
    
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    
    return HuggingFaceEmbeddings(
        model_name=model_name,
        cache_folder="./model_cache"
    )