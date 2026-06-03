# Smart FAQ Chatbot with Google Gemini AI Fallback

A professional, hybrid-architecture customer support chatbot built using FastAPI. The application efficiently routes user inquiries by first conducting local semantic similarity searches against an internal FAQ knowledge base, dynamically failing over to the advanced Google Gemini AI engine for open-ended, contextual user questions.

---

## 🎯 Purpose & Core Value
In modern e-commerce and SaaS applications, routing every single user inquiry directly to a cloud-hosted Large Language Model (LLM) is cost-prohibitive and introduces unnecessary latency. 

This project demonstrates an optimized solution that:
1. **Reduces API Costs:** Handles routine, standard questions locally using embedded vector comparisons without querying external services.
2. **Maintains Human-Like Flexibility:** Smoothly transitions to Google’s live Gemini model when a user asks complex, follow-up, or out-of-scope questions, preserving conversation history for natural dialog.

---

## 🛠️ Core Technologies Used

* **Backend Framework:** `FastAPI` (Python) - Selected for high performance, automatic data validation with Pydantic, and native asynchronous execution capabilities.
* **Semantic Search Engine:** `Sentence-Transformers` (`all-MiniLM-L6-v2`) - Provides fast, localized mapping of natural sentences into dense vector embeddings to calculate cosine similarity scores.
* **AI Model Pipeline:** `Google GenAI SDK` (`gemini-2.5-flash`) - Leveraged for highly accurate context resolution, conversational memory parsing, and system-prompt adherence.
* **Tensor Mathematics:** `PyTorch` - Drives the underlying deep learning execution for generating prompt embeddings.
* **Frontend Layer:** `HTML5`, `CSS3`, `JavaScript` (via FastAPI `Jinja2Templates`) - Provides a clean, responsive web chat user interface.

---

## 🔐 API Authentication Architecture

To strictly adhere to secure production software practices, **this application completely eliminates hardcoded API keys.** Instead, the application implements **Environment-Based Tokenization**:
1. At startup, `main.py` looks directly at the operating system's system memory using `os.getenv("GEMINI_API_KEY")`.
2. When the backend initializes `genai.Client()`, it leaves the parameter empty. The modern Google GenAI SDK automatically grabs the active system memory string, wraps it into secure HTTP headers, and handles authorization seamlessly.
3. This prevents credential leaks, making the project safe to share, publish, or upload to public/private storage drives.

---

## 🚀 Architectural Workflow

1. **User Submits Query:** The text input is processed and converted into a localized mathematical vector tensor.
2. **Local Assessment:** A mathematical Cosine Similarity match is generated against pre-embedded FAQ data points.
3. **Threshold Check:**
   * **Score ≥ 0.50:** The script immediately serves the local pre-verified answer (Low cost, near-zero latency).
   * **Score < 0.50:** The script bundles the conversation history with a structural retail persona system prompt and requests generation from the live `gemini-2.5-flash` endpoint.

---

## ⚙️ Installation & Setup Guide

### 1. Prerequisites
Ensure you have **Python 3.10 or higher** installed on your operating system.

### 2. Dependency Configuration
Extract the project archive, navigate into the source directory via your terminal/command prompt, and execute the following package install script:
```bash
pip install fastapi uvicorn sentence-transformers torch google-genai jinja2