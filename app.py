import os
import streamlit as st

from rag.pdf_processor import (
    extract_text_from_pdf,
    create_chunks
)

from rag.vector_store import create_vector_store

from rag.chatbot import get_answer


# Page configuration

st.set_page_config(
    page_title="ISRO Recruitment AI Assistant",
    page_icon="🚀",
    layout="wide"
)


# Application title

st.title("🚀 ISRO Recruitment AI Assistant")

st.write(
    "Your AI-powered assistant for understanding "
    "ISRO recruitment notifications."
)


# Session state

if "messages" not in st.session_state:

    st.session_state.messages = []


# Sidebar

st.sidebar.header("📄 Document Management")

uploaded_files = st.sidebar.file_uploader(
    "Upload ISRO Recruitment PDFs",
    type=["pdf"],
    accept_multiple_files=True
)


# Process documents

if st.sidebar.button("Process Documents"):

    if not uploaded_files:

        st.sidebar.warning("Please upload PDF documents.")

    else:

        all_chunks = []

        os.makedirs("data/documents", exist_ok=True)

        with st.spinner("Processing documents..."):

            for uploaded_file in uploaded_files:

                file_path = os.path.join(
                    "data/documents",
                    uploaded_file.name
                )

                with open(file_path, "wb") as file:

                    file.write(uploaded_file.getbuffer())

                pages = extract_text_from_pdf(file_path)

                chunks = create_chunks(pages)

                for chunk in chunks:

                    chunk["source"] = uploaded_file.name

                all_chunks.extend(chunks)

            if all_chunks:

                total = create_vector_store(all_chunks)

                st.session_state.messages = []

                st.sidebar.success(
                    f"Successfully indexed {total} chunks!"
                )

            else:

                st.sidebar.error(
                    "No extractable text found in the PDFs."
                )


st.sidebar.markdown("---")

st.sidebar.info(
    "Upload official ISRO recruitment notifications "
    "to get accurate document-based answers."
)


# Display previous messages

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# Chat interface

question = st.chat_input(
    "Ask something about ISRO recruitment..."
)


if question:

    # Display user question

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(question)


    # Generate answer

    with st.chat_message("assistant"):

        with st.spinner("Searching ISRO documents..."):

            try:

                answer = get_answer(question)

                st.markdown(answer)

            except Exception as error:

                answer = f"An error occurred: {error}"

                st.error(answer)


    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })