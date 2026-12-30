
import hashlib
import streamlit as st

from study_flow import run_study_flow
from study_memory import save_memory, get_recent_memories


# --------------------------------
# 1. Application configuration
# --------------------------------

st.set_page_config(
    page_title="Local AI Study Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Local AI Study Assistant")

st.caption(
    "Powered by Streamlit, CrewAI, Ollama and Qwen"
)


# --------------------------------
# 2. Initialize session state
# --------------------------------

defaults = {
    "messages": [],
    "pdf_file_id": None,
    "pdf_chunks": None,
    "pdf_embeddings": None
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------
# 3. Sidebar navigation
# --------------------------------

st.sidebar.title("📚 Study Assistant")

page = st.sidebar.radio(
    "Choose a page",
    [
        "Chat",
        "PDF Documents",
        "Study History",
        "About"
    ]
)

st.sidebar.markdown("---")

st.sidebar.write("Local AI Model")
st.sidebar.code("qwen2.5-coder:1.5b")

if st.sidebar.button("🗑️ Clear Chat"):

    st.session_state.messages = []

    st.rerun()


# --------------------------------
# 4. Chat page
# --------------------------------

if page == "Chat":

    st.header("🤖 Chat with Your AI Tutor")

    st.write(
        "Ask questions and learn with your local AI study team."
    )

    # Display previous messages
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Accept a new question
    prompt = st.chat_input("Ask a study question...")

    if prompt:

        st.session_state.messages.append({
            "role": "user",
            "content": prompt
        })

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):

            with st.spinner("Your AI study team is working..."):

                try:

                    answer = run_study_flow(
                        question=prompt,
                        topic="General Studies"
                    )

                    answer = str(answer)

                except Exception as error:

                    answer = (
                        "Sorry, I couldn't generate an answer. "
                        "Please check that Ollama is running "
                        "and that your CrewAI configuration is correct."
                    )

                    st.error(f"Technical details: {error}")

                st.markdown(answer)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })


# --------------------------------
# 5. PDF question-answering page
# --------------------------------

elif page == "PDF Documents":

    st.header("📄 Chat with Your PDF")

    st.write(
        "Upload a text-based PDF and ask questions about it."
    )

    uploaded_file = st.file_uploader(
        "Choose a PDF document",
        type=["pdf"]
    )

    if uploaded_file:

        file_bytes = uploaded_file.getvalue()

        file_id = hashlib.sha256(
            file_bytes
        ).hexdigest()

        if st.session_state.pdf_file_id != file_id:

            from pdf_qa import process_pdf

            with st.spinner("Reading and processing your PDF..."):

                try:

                    uploaded_file.seek(0)

                    chunks, embeddings = process_pdf(
                        uploaded_file
                    )

                    st.session_state.pdf_chunks = chunks
                    st.session_state.pdf_embeddings = embeddings
                    st.session_state.pdf_file_id = file_id

                    st.success("PDF processed successfully!")

                except Exception as error:

                    st.error(f"PDF processing failed: {error}")

        if st.session_state.pdf_file_id == file_id:

            st.success(f"Ready: {uploaded_file.name}")

            question = st.text_input(
                "Ask a question about this PDF"
            )

            if st.button("Ask PDF"):

                if question.strip():

                    from pdf_qa import ask_pdf_question

                    with st.spinner("Searching the PDF and asking Qwen..."):

                        try:

                            answer = ask_pdf_question(
                                question,
                                st.session_state.pdf_chunks,
                                st.session_state.pdf_embeddings
                            )

                            save_memory(
                                f"PDF: {uploaded_file.name}",
                                question,
                                answer
                            )

                            st.subheader("Answer")
                            st.write(answer)

                        except Exception as error:

                            st.error(
                                f"Could not answer the question: {error}"
                            )

                else:

                    st.warning("Please enter a question.")


# --------------------------------
# 6. Study history page
# --------------------------------

elif page == "Study History":

    st.header("📚 Your Study History")

    memories = get_recent_memories(30)

    if memories:

        for memory in memories:

            topic, question, answer, created_at = memory

            with st.expander(question):

                st.write("**Topic:**", topic)

                st.write("**Answer:**")

                st.markdown(answer)

                st.caption(created_at)

    else:

        st.info(
            "No study history yet. Ask a question in the Chat page "
            "or upload a PDF."
        )


# --------------------------------
# 7. About page
# --------------------------------

elif page == "About":

    st.header("ℹ️ About This Application")

    st.markdown("""
    Welcome to your Local AI Study Assistant!

    **Technologies used:**

    - Python
    - Streamlit
    - CrewAI Agents
    - CrewAI Flows
    - Ollama
    - Qwen 2.5 Coder
    - PyPDF
    - Sentence Transformers
    - SQLite

    **Features:**

    - Local AI question answering
    - Researcher and Tutor agents
    - PDF question answering using RAG
    - Persistent study history
    - Workflow coordination using CrewAI Flow

    Your AI model runs locally through Ollama.
    """)
