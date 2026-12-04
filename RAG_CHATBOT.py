
import os
import tempfile
import hashlib
import html

import streamlit as st
from dotenv import load_dotenv

# LangChain imports
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq


# ==========================================
# 1. CONFIGURATION
# ==========================================

load_dotenv()

st.set_page_config(
    page_title="AI Learning Coach",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

/* Main Background */

.stApp {
    background-color: #0b0d12;
    color: #ffffff;
}

/* Main Container */

.block-container {
    max-width: 1100px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background-color: #11141d;
    border-right: 1px solid #252a36;
}

[data-testid="stSidebar"] h2 {
    color: #ffffff;
}

/* Main Heading */

.main-title {
    font-size: 36px;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 5px;
}

.subtitle {
    color: #9298a8;
    font-size: 15px;
    margin-bottom: 30px;
}

/* Welcome Card */

.welcome-card {
    background: linear-gradient(
        135deg,
        #191d2b,
        #242035
    );
    border: 1px solid #353047;
    border-radius: 18px;
    padding: 35px;
    margin-top: 20px;
    margin-bottom: 25px;
}

.welcome-card h2 {
    color: white;
    font-size: 25px;
}

.welcome-card p {
    color: #b3b6c5;
    font-size: 15px;
}

/* Feature Cards */

.feature-card {
    background-color: #171b26;
    border: 1px solid #292e3d;
    padding: 20px;
    border-radius: 14px;
    min-height: 125px;
}

.feature-card h3 {
    color: #ffffff;
    font-size: 17px;
}

.feature-card p {
    color: #9da3b4;
    font-size: 13px;
}

/* Upload Section */

[data-testid="stFileUploader"] {
    background-color: #191d29;
    border: 1px dashed #6660a8;
    border-radius: 12px;
    padding: 12px;
}

/* Buttons */

.stButton > button {
    background: #7259db;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 18px;
    font-weight: 600;
}

.stButton > button:hover {
    background: #8974ed;
    color: white;
}

/* Chat Messages */

[data-testid="stChatMessage"] {
    background-color: #171b26;
    border: 1px solid #292e3d;
    border-radius: 14px;
    padding: 15px;
    margin-bottom: 15px;
}

/* Chat Input */

[data-testid="stChatInput"] {
    background-color: #171b26;
    border: 1px solid #393d50;
    border-radius: 12px;
}

[data-testid="stChatInput"] textarea {
    color: white !important;
}

/* Success Card */

.success-card {
    background-color: #102b21;
    border: 1px solid #1d704c;
    color: #8de4b6;
    padding: 15px;
    border-radius: 12px;
    margin: 15px 0;
}

/* Status */

.status-text {
    color: #a3a9b9;
    font-size: 13px;
}

/* Divider */

hr {
    border-color: #292e3d;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "file_signature" not in st.session_state:
    st.session_state.file_signature = None

if "initial_questions_done" not in st.session_state:
    st.session_state.initial_questions_done = False


# ==========================================
# 4. SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("## 🤖 AI Learning Coach")

    st.caption("Your personal AI document assistant")

    st.divider()

    st.markdown("### 📁 Upload Documents")

    uploaded_files = st.file_uploader(
        "Upload your PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    st.divider()

    st.markdown("### ✨ Features")

    st.markdown("""
    - 📄 PDF Document Analysis
    - 🧠 AI-powered Answers
    - 🔍 Smart Information Retrieval
    - 💬 Interactive Chat
    - 📚 Context-based Learning
    """)

    st.divider()

    if st.session_state.retriever:

        st.success("Documents Ready")

    else:

        st.info("Upload PDFs to get started.")

    st.markdown("---")

    st.caption("Powered by LangChain & Groq")


# ==========================================
# 5. MAIN HEADER
# ==========================================

st.markdown(
    '<div class="main-title">AI Learning Coach</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Your intelligent PDF assistant. Upload documents, '
    'ask questions and get instant AI-powered answers.'
    '</div>',
    unsafe_allow_html=True
)


# ==========================================
# 6. PDF PROCESSING FUNCTION
# ==========================================

def process_pdfs(files):

    documents = []

    for pdf in files:

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as temp:

            temp.write(pdf.getvalue())
            temp_path = temp.name

        try:

            loader = PyPDFLoader(temp_path)

            documents.extend(loader.load())

        finally:

            if os.path.exists(temp_path):
                os.remove(temp_path)

    if not documents:
        raise ValueError("No readable content found in PDF.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 4}
    )

    return retriever


# ==========================================
# 7. RAG QUESTION ANSWERING
# ==========================================

def get_answer(question):

    docs = st.session_state.retriever.invoke(question)

    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    prompt = PromptTemplate(
        input_variables=["context", "question"],

        template="""
You are an AI Learning Coach.

Answer ONLY using the information
provided in the uploaded PDF context.

Rules:

1. Do not guess or invent information.
2. Give clear and simple answers.
3. Keep answers easy to understand.
4. Use bullet points when required.
5. If the answer is unavailable, reply:

"I couldn't find this information
in the uploaded documents."

Context:
{context}

Question:
{question}

Answer:
"""
    )

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing from the .env file."
        )

    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0,
        api_key=api_key
    )

    final_prompt = prompt.invoke({
        "context": context,
        "question": question
    })

    response = llm.invoke(final_prompt)

    return response.content, docs


# ==========================================
# 8. PDF UPLOAD PROCESSING
# ==========================================

if uploaded_files:

    signature_hash = hashlib.sha256()

    for pdf in uploaded_files:

        signature_hash.update(pdf.name.encode())
        signature_hash.update(pdf.getvalue())

    signature = signature_hash.hexdigest()

    if signature != st.session_state.file_signature:

        with st.spinner("🔄 Processing your documents..."):

            try:

                st.session_state.retriever = process_pdfs(
                    uploaded_files
                )

                st.session_state.file_signature = signature

                st.session_state.messages = []

                st.session_state.initial_questions_done = False

            except Exception as e:

                st.error(f"PDF Processing Error: {e}")
                st.stop()

    st.markdown("""
    <div class="success-card">
        ✅ Documents processed successfully!
        Your AI Learning Coach is ready.
    </div>
    """, unsafe_allow_html=True)


    # ======================================
    # 9. AUTOMATIC OFFER LETTER QUESTIONS
    # ======================================

    if not st.session_state.initial_questions_done:

        questions = [

            "Can you tell me who got the offer letter?",

            "Can you tell me which company offer letter you received?"

        ]

        for question in questions:

            st.session_state.messages.append({
                "role": "user",
                "content": question
            })

            try:

                with st.spinner("Finding information..."):

                    answer, docs = get_answer(question)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as e:

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"Error: {e}"
                })

        st.session_state.initial_questions_done = True


    # ======================================
    # 10. CHAT SECTION
    # ======================================

    st.markdown("### 💬 Chat with your Documents")

    st.caption(
        "Ask anything related to your uploaded PDF documents."
    )

    # Display previous messages

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])


    # ======================================
    # 11. CHAT INPUT
    # ======================================

    query = st.chat_input(
        "Ask a question about your documents..."
    )

    if query:

        st.session_state.messages.append({
            "role": "user",
            "content": query
        })

        try:

            with st.spinner("🤖 AI is thinking..."):

                answer, docs = get_answer(query)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

        except Exception as e:

            st.session_state.messages.append({
                "role": "assistant",
                "content": f"Error: {e}"
            })

        st.rerun()


    # ======================================
    # 12. RETRIEVED CONTEXT
    # ======================================

    with st.expander("🔍 View Retrieved Context"):

        if st.session_state.messages:

            latest_question = next(
                (
                    m["content"]
                    for m in reversed(st.session_state.messages)
                    if m["role"] == "user"
                ),
                None
            )

            if latest_question:

                docs = st.session_state.retriever.invoke(
                    latest_question
                )

                for i, doc in enumerate(docs, 1):

                    st.markdown(f"#### 📄 Chunk {i}")

                    st.write(doc.page_content)

                    st.divider()


# ==========================================
# 13. WELCOME SCREEN
# ==========================================

else:

    st.markdown("""
    <div class="welcome-card">

        <h2>👋 Welcome to AI Learning Coach!</h2>

        <p>
        Your personal AI assistant for understanding
        and analyzing PDF documents.
        </p>

        <p>
        Upload your PDF documents using the sidebar
        and start asking questions.
        </p>

    </div>
    """, unsafe_allow_html=True)


    st.markdown("### ✨ What can you do?")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("""
        <div class="feature-card">

            <h3>📄 PDF Analysis</h3>

            <p>
            Upload multiple PDF documents
            and extract useful information.
            </p>

        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="feature-card">

            <h3>🧠 Smart AI</h3>

            <p>
            Get intelligent answers
            using your uploaded documents.
            </p>

        </div>
        """, unsafe_allow_html=True)

    with col3:

        st.markdown("""
        <div class="feature-card">

            <h3>💬 Interactive Chat</h3>

            <p>
            Ask questions and receive
            simple, context-based answers.
            </p>

        </div>
        """, unsafe_allow_html=True)


    st.markdown("")

    st.info(
        "👈 Start by uploading one or more PDF files "
        "from the sidebar."
    )


    # Reset document state

    st.session_state.retriever = None
    st.session_state.file_signature = None
    st.session_state.messages = []
    st.session_state.initial_questions_done = False