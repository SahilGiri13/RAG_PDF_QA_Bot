import os 
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_classic.chains import retrieval_qa
from langchain_classic.chains import RetrievalQA

## Load environment variables from .env file
load_dotenv()
working_dir = os.path.dirname(os.path.realpath(__file__))

## load the embedding model
embedding = HuggingFaceEmbeddings()

## Load the from groq
llm = ChatGroq(
    model = "openai/gpt-oss-120b",
    temperature = 0.1,

)

## define function to process document to chromadb
def process_document_to_chroma_db(file_name):
    loder = PyPDFLoader(f"{working_dir}/{file_name}")
    document = loder.load()
    ## split the text into chunks for embedding
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = 2000,
        chunk_overlap = 200,

    )
    text = text_splitter.split_documents(document)

    ## store the document chunks in a chroma vector database
    vector_db = Chroma.from_documents(
        documents = text,
        embedding = embedding,
        persist_directory = f"{working_dir}/doc_vectorstore"
        
    )
    return 0

## create another function for question answer 

def answer_question(user_question):
    ## load the persistent croma vector database
    vectordb = Chroma(
        persist_directory = f"{working_dir}/doc_vectorstore",
        embedding_function = embedding
    )

    # create a retriever for document search
    retriever = vectordb.as_retriever()

    ## create a RetrivalQA chain to answer user question using openai/gpt-oss-120b
    qa_chain = RetrievalQA.from_chain_type(
        llm = llm,
        retriever = retriever,
        chain_type = "stuff",
    )

    response = qa_chain.invoke({"query": user_question})
    answer = response["result"]
    return answer