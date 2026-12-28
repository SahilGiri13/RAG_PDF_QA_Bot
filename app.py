import os
import streamlit as st
from rag_utility import process_document_to_chroma_db, answer_question

## set the working directory
working_dir = os.path.dirname(os.path.abspath(__file__))

## setup of the frontend app
st.title("📜 AI PDF Document Assistant 🤖")
st.subheader("🤖 Welcome to Your Intelligent PDF Reader!")
st.caption(
    "An intelligent RAG-based PDF question-answering system powered by LangChain, ChromaDB, and Groq LLM." 
)

st.markdown("""
Transform your documents into an interactive knowledge assistant.
Simply upload your PDF, ask questions, and receive
AI-powered answers based on your document. 

**✨ Key Features**
- 📄 Upload and process PDF documents.
- 🔍 Retrieve relevant information using RAG.
- 💬 Ask questions in natural language.
- 🧠 Generate intelligent responses using Groq LLM.
- 🌐 Ask general questions beyond your uploaded documents.
""")

## file uploader
uploaded_file = st.file_uploader("Upload a PDF File",type = ["PDF"])
if uploaded_file is not None:
    #define save path
    save_path = os.path.join(working_dir,uploaded_file.name)
    ##save the file 
    with open (save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    process_document = process_document_to_chroma_db(uploaded_file.name)
    st.info("Document Pro essed Successfully")

### get user input
user_question = st.text_area("✍️ Ask anything about your document and get an intelligent answer....")

## creating a button
if st.button("Answer"):
    answer = answer_question(user_question)
    st.markdown("🚀 Generate AI Answer")
    st.markdown(answer)