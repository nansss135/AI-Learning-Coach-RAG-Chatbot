import os

import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

st.set_page_config(page_title="AI Learning Coach - RAG Chatbot", page_icon="📄")
st.title("📄 AI Learning Coach - RAG Chatbot")

if not GOOGLE_API_KEY:
    st.error("GOOGLE_API_KEY not found. Add it to a .env file and restart the app.")
    st.stop()

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []          # chat history
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None     # FAISS index
if "files_signature" not in st.session_state:
    st.session_state.files_signature = None  # to detect changed uploads


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def extract_text_from_pdfs(pdf_files):
    """Read all pages from all uploaded PDFs and return one big string."""
    text = ""
    for pdf in pdf_files:
        reader = PdfReader(pdf)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text


def build_vectorstore(text):
    """Split text into chunks, embed them, and store them in FAISS."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_text(text)

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=GOOGLE_API_KEY,
    )
    return FAISS.from_texts(chunks, embedding=embeddings)


def get_answer(question):
    """Retrieve relevant chunks and ask Gemini to answer from them."""
    docs = st.session_state.vectorstore.similarity_search(question, k=4)
    context = "\n\n".join(doc.page_content for doc in docs)

    prompt = ChatPromptTemplate.from_template(
        """You are an AI Learning Coach. Answer the question using ONLY the
context below. Keep the answer short and direct, and put the key answer
in **bold**. If the answer is not in the context, say:
"I couldn't find that in the uploaded PDFs."

Context:
{context}

Question:
{question}

Answer:"""
    )

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=GOOGLE_API_KEY,
        temperature=0.2,
    )
    chain = prompt | llm
    response = chain.invoke({"context": context, "question": question})
    return response.content


# ---------------------------------------------------------------------------
# Upload section
# ---------------------------------------------------------------------------
st.subheader("Upload PDFs")
uploaded_files = st.file_uploader(
    "Upload PDFs",
    type=["pdf"],
    accept_multiple_files=True,
    label_visibility="collapsed",
)

if uploaded_files:
    signature = tuple((f.name, f.size) for f in uploaded_files)

    # Only (re)process when the set of files changes
    if signature != st.session_state.files_signature:
        with st.spinner("Processing PDFs..."):
            raw_text = extract_text_from_pdfs(uploaded_files)
            if raw_text.strip():
                st.session_state.vectorstore = build_vectorstore(raw_text)
                st.session_state.files_signature = signature
                st.session_state.messages = []  # fresh chat for new documents
            else:
                st.session_state.vectorstore = None
                st.error("Could not extract any text from the uploaded PDFs.")

    if st.session_state.vectorstore is not None:
        st.success("PDFs processed.")
else:
    # Files removed -> reset everything
    st.session_state.vectorstore = None
    st.session_state.files_signature = None
    st.session_state.messages = []

# ---------------------------------------------------------------------------
# Chat history
# ---------------------------------------------------------------------------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ---------------------------------------------------------------------------
# Chat input
# ---------------------------------------------------------------------------
question = st.chat_input("Ask a question...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if st.session_state.vectorstore is None:
            answer = "Please upload a PDF first."
        else:
            with st.spinner("Thinking..."):
                answer = get_answer(question)
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
