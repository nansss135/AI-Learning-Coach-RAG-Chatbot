# 🤖 AI Learning Coach – RAG Chatbot

An AI-powered **Retrieval-Augmented Generation (RAG) Chatbot** that allows users to upload PDF documents and interact with them through natural language questions.

The chatbot retrieves relevant information from uploaded PDFs and generates simple, context-based answers using Large Language Models (LLMs).

## 🚀 Features

- 📄 **Multiple PDF Upload:** Upload multiple PDF documents.
- 🧠 **AI-Powered Question Answering:** Ask questions and receive intelligent responses.
- 🔍 **Semantic Search:** Retrieve relevant information using vector embeddings.
- 💬 **Interactive Chat Interface:** Chat with your uploaded documents.
- 📚 **Context-Based Responses:** Generate answers using information from uploaded PDFs.
- ⚡ **Automatic Document Processing:** Extract, split, and process PDF content.
- 🔎 **Retrieved Context:** View the information retrieved from documents.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| Streamlit | User Interface |
| LangChain | RAG Framework |
| Groq API | LLM Integration |
| HuggingFace | Text Embeddings |
| Sentence Transformers | Embedding Model |
| ChromaDB | Vector Database |
| PyPDF | PDF Document Processing |

## 🏗️ Project Architecture

The chatbot follows a Retrieval-Augmented Generation (RAG) architecture.

1. **PDF Upload:** Users upload PDF documents.
2. **Text Extraction:** Extract text from uploaded PDFs.
3. **Text Splitting:** Divide extracted text into smaller chunks.
4. **Embeddings Generation:** Convert text chunks into vector embeddings using HuggingFace.
5. **Vector Storage:** Store embeddings in ChromaDB.
6. **Information Retrieval:** Retrieve relevant document chunks based on user questions.
7. **Answer Generation:** Send retrieved context and questions to the Groq LLM.
8. **Response Display:** Display AI-generated answers through Streamlit.

## 📂 Project Structure

```text
AI-Learning-Coach-RAG-Chatbot/
│
├── venv/
│
├── app.py
│
├── RAG_CHATBOT.py
│
├── requirements.txt
│
├── .env
│
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/AI-Learning-Coach-RAG-Chatbot.git
```

### 2. Navigate to the Project Folder

```bash
cd AI-Learning-Coach-RAG-Chatbot
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate Virtual Environment

For Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

Ensure the following packages are installed:

```bash
pip install streamlit python-dotenv langchain langchain-community langchain-text-splitters langchain-huggingface sentence-transformers langchain-chroma chromadb langchain-groq pypdf
```

### 6. Configure API Key

Create a `.env` file in the project directory.

Add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key
```

**Note:** Never upload your actual API key or `.env` file to GitHub.

### 7. Run the Application

```bash
streamlit run RAG_CHATBOT.py
```

The application will open in your browser.

## 💡 How to Use

1. Open the AI Learning Coach application.
2. Upload one or more PDF documents.
3. Wait for document processing to complete.
4. Ask questions related to your uploaded documents.
5. Receive AI-generated answers based on the document content.
6. Explore retrieved context to understand the source information.

## 🔮 Future Enhancements

- Support for additional document formats.
- Chat history management.
- Improved document management.
- Enhanced conversational memory.
- Deployment on Streamlit Community Cloud.

## 👩‍💻 Developer
Nandani Rajput

**Developed as an AI-powered document question-answering project using Retrieval-Augmented Generation (RAG).**

### ⭐ If you find this project useful, consider giving it a star!
