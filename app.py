# app.py
import streamlit as st
from Load_Document import load_documents
from Type_Detection import file_type_detector
from Model_File import create_model
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_core.prompts import PromptTemplate
from langchain_classic.memory import ConversationBufferMemory
from langchain_classic.chains import ConversationalRetrievalChain, LLMChain
from langchain_classic.chains.question_answering import load_qa_chain

import os
import tempfile
import json

st.set_page_config(page_title="📚 Chat with Document", layout="wide")
st.title("📚 Chat with Your Document or Link")

uploaded_file = st.file_uploader("Upload a file", type=["pdf", "csv", "xlsx", "txt"])
link_input = st.text_input("Or paste a link to a webpage")

if uploaded_file or link_input:
    # Determine unique identifier for input source
    source_key = uploaded_file.name if uploaded_file else link_input.strip()

    # Reset QA chain if source changes
    if "current_source" not in st.session_state or st.session_state.current_source != source_key:
        st.session_state.current_source = source_key
        st.session_state.qa_chain = None
        st.session_state.chat_history = []

    if st.session_state.qa_chain is None:
        if uploaded_file:
            suffix = os.path.splitext(uploaded_file.name)[1]
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
                tmp_file.write(uploaded_file.read())
                file_path = tmp_file.name
            file_type = file_type_detector(uploaded_file.name)
        else:
            file_path = link_input.strip()
            file_type = file_type_detector(file_path)

        st.success(f"Detected file type: {file_type}")
        with st.spinner("Loading and processing document..."):
            docs = load_documents(file_type, file_path)
            splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
            splits = splitter.split_documents(docs)

            embedding_model = OllamaEmbeddings(model="nomic-embed-text")
            vectorstore = FAISS.from_documents(splits, embedding_model)

            # Enhanced Strict Prompt
            prompt_template = PromptTemplate.from_template(
                """You are a precise assistant answering questions based strictly on the provided document context.

Instructions:
1. Base your answer ONLY on the provided context below.
2. Do NOT invent, assume, or hallucinate connections between unrelated sections of the context (for example, do not claim an achievement or metric belongs to a project unless the context explicitly states so).
3. If the question asks for general information (like achievements, skills, education), list the actual facts from the matching section of the document accurately.

Context:
{context}

Question:
{question}

Answer:"""
            )

            llm = create_model()
            combine_docs_chain = load_qa_chain(llm=llm, chain_type="stuff", prompt=prompt_template)

            question_gen_prompt = PromptTemplate.from_template(
                "Given the following conversation and a follow up question, rephrase the follow up question to be a standalone question.\n"
                "CRITICAL: If the follow up question asks about a new general topic (such as achievements, education, skills, experience), DO NOT constrain it to the previous project or company. Keep it broad as a standalone question about the user or document.\n\n"
                "Chat History:\n{chat_history}\nFollow Up Input: {question}\nStandalone question:"
            )
            question_generator = LLMChain(llm=llm, prompt=question_gen_prompt)

            memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

            st.session_state.qa_chain = ConversationalRetrievalChain(
                retriever=vectorstore.as_retriever(search_kwargs={"k": 6}),
                combine_docs_chain=combine_docs_chain,
                question_generator=question_generator,
                memory=memory
            )


    st.subheader("Start Chatting")
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    user_query = st.chat_input("Ask a question about the document...")
    if user_query:
        with st.spinner("Thinking..."):
            response = st.session_state.qa_chain.invoke({"question": user_query})
            answer = response["answer"]
            st.session_state.chat_history.append((user_query, answer))

    for i, (user_msg, ai_msg) in enumerate(st.session_state.chat_history):
        st.chat_message("user", avatar="🧑‍💻").write(user_msg)
        st.chat_message("assistant", avatar="🤖").write(ai_msg)

    # Download conversation as JSON
    if st.session_state.chat_history:
        conversation_data = [{"user": u, "assistant": a} for u, a in st.session_state.chat_history]
        json_data = json.dumps(conversation_data, indent=2)
        st.download_button(
            label="💾 Download Conversation",
            data=json_data,
            file_name="chat_conversation.json",
            mime="application/json"
        )

