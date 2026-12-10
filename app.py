
import streamlit as st
from rag_pipeline import df, vector_index, answer_question, REFUSAL_MESSAGE

# Page configuration
st.set_page_config(
    page_title="College FAQ RAG Chatbot",
    page_icon="🎓",
    layout="wide"
)

# Application heading
st.title("🎓 College FAQ Chatbot")
st.write(
    "Ask questions about admissions, courses, fees, "
    "hostel facilities, placements and campus services."
)

st.caption("Powered by Retrieval-Augmented Generation (RAG)")

# Sidebar
with st.sidebar:
    st.header("About the Chatbot")
    st.write("This chatbot retrieves information from a college FAQ dataset.")

    st.metric("Dataset Records", len(df))
    st.metric("FAISS Indexed Records", vector_index.ntotal)

    st.divider()
    st.write("**Technology Stack**")
    st.write("- Python")
    st.write("- Pandas")
    st.write("- Sentence Transformers")
    st.write("- FAISS")
    st.write("- Ollama (Qwen 2.5:3B)")
    st.write("- Streamlit")

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant" and "sources" in message:
            with st.expander("View Retrieved Sources"):
                for source in message["sources"]:
                    st.write(f"**Category:** {source['category']}")
                    st.write(f"**Question:** {source['question']}")
                    st.write(f"**Similarity Score:** {source['score']:.4f}")
                    st.divider()

# User question input
question = st.chat_input("Ask your college-related question...")

if question:
    # Display user question
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # Generate chatbot response
    with st.chat_message("assistant"):
        with st.spinner("Searching the dataset and generating an answer..."):
            try:
                answer, retrieved_documents = answer_question(
                    question, df, vector_index
                )

                st.markdown(answer)

                # Prepare source information
                sources = []

                for item in retrieved_documents:
                    record = item["record"]

                    sources.append({
                        "category": str(record["category"]),
                        "question": str(record["question"]),
                        "score": item["score"]
                    })

                # Display retrieved sources
                if sources:
                    with st.expander("View Retrieved Sources"):
                        for source in sources:
                            st.write(f"**Category:** {source['category']}")
                            st.write(f"**Question:** {source['question']}")
                            st.write(
                                f"**Similarity Score:** {source['score']:.4f}"
                            )
                            st.divider()

                # Save assistant response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as error:
                st.error(f"Something went wrong: {error}")
