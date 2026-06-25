import os

import streamlit as st

from rag_chain import PERSIST_DIR, get_chain

st.set_page_config(page_title="RAG Chatbot", page_icon="💬")
st.title("RAG Chatbot")

if not os.path.isdir(PERSIST_DIR):
    st.error(f"No vector store found at '{PERSIST_DIR}/'. Run `python ingest.py` first.")
    st.stop()

if "chain" not in st.session_state:
    st.session_state.chain = get_chain()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if question := st.chat_input("Ask a question about your document..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = st.session_state.chain.invoke({"input": question})
            answer = response["answer"]
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
