import streamlit as st
from pypdf import PdfReader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import HuggingFacePipeline

from transformers import pipeline


# ------------------------------
# Page Config
# ------------------------------
st.set_page_config(page_title="MyBot", layout="wide")


# ------------------------------
# Main Header
# ------------------------------
st.markdown(
    "<h1 style='text-align: center;'>🤖 Elyon</h1>",
    unsafe_allow_html=True
)
st.markdown(
    "<h4 style='text-align: center;'>Your personalised PDF chatbot!!</h4>",
    unsafe_allow_html=True
)

st.divider()


# ------------------------------
# Sidebar
# ------------------------------
with st.sidebar:
    st.title("📂 Your Docs")
    pdf = st.file_uploader(
        "Upload your PDF and start asking questions",
        type="pdf"
    )


# ------------------------------
# Main Logic
# ------------------------------
if pdf is not None:
    # Read PDF
    reader = PdfReader(pdf)
    text = ""

    for page in reader.pages:
        text += page.extract_text() or ""

    if not text.strip():
        st.error("❌ No text found in PDF")
        st.stop()

    # ------------------------------
    # Text Splitting
    # ------------------------------
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_text(text)

    # ------------------------------
    # Embeddings + Vector Store
    # ------------------------------
    with st.spinner("Creating embeddings..."):
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        vectorstore = FAISS.from_texts(chunks, embeddings)
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # ------------------------------
    # Load Local LLM
    # ------------------------------
    with st.spinner("Loading language model..."):
        generator = pipeline(
            "text2text-generation",
            model="google/flan-t5-base",
            max_length=256
        )
        llm = HuggingFacePipeline(pipeline=generator)

    # ------------------------------
    # Chat UI
    # ------------------------------
    st.subheader("💬 Ask questions about your PDF")
    question = st.text_input("Enter your question")

    if question:
        with st.spinner("Thinking..."):
            docs = retriever.invoke(question)


            context = "\n\n".join(doc.page_content for doc in docs)

            prompt = f"""
Answer the question using ONLY the context below.

Context:
{context}

Question:
{question}
"""

            answer = llm.invoke(prompt)


        st.markdown("### ✅ Answer")
        st.write(answer)

else:
    st.info("👈 Upload a PDF from the sidebar to begin")
