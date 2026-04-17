
import os
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


llm = HuggingFaceEndpoint(
    repo_id="openai/gpt-oss-120b",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
)

model = ChatHuggingFace(llm = llm)

def get_medical_chain(retriever):
    template = """ You are a professional medical assistant.
    use only provided context to answer the questions. \n {context}
    Questions: {question}

    SAFETY RULES:
    1. If the answer is not in the context, say "I don't know based on my current medical records."
    2. Do not use outside knowledge. Only provide symptoms and treatments from the context.
    """


    prompts = ChatPromptTemplate.from_template(template)
    parser = StrOutputParser()

    Chain = {"context": retriever , "question": RunnablePassthrough()} | prompts | model | parser

    return Chain