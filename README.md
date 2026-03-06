# LangGraph Agentic RAG: Financial Analyst

Hey there! 👋 Welcome to my LangGraph experiment. This project is a proof-of-concept for an **Agentic RAG** (Retrieval-Augmented Generation) system built to act like a financial due diligence analyst. 

The idea here is pretty simple but powerful: instead of just blindly fetching documents from a vector database and summarizing them, the agent is *smart* about it. It decides *when* to look at internal documents, evaluates if what it found was actually useful, and turns to the live web if it hits a dead end. 

### What it does:
- **Intelligent Routing**: When you ask a question, the LLM decides upfront if it needs to search internal files (like a 10-K) or browse the web for recent news.
- **Self-Correction & Grading**: If it searches the internal Vector DB (FAISS) and the chunks aren't relevant to your question, it won't hallucinate. It grades the documents as a "No" and falls back to a DuckDuckGo web search.
- **Tool Use**: It's equipped with a Python-based calculator tool to do exact math (like figuring out margin differences or P/E ratios) rather than relying on the LLM's inherently flawed math skills.

### Tech Stack
- **LangGraph**: Used for setting up the state machine, nodes, and conditional edges that make the agent "agentic".
- **Groq & Llama 3**: We're using `llama-3.1-8b-instant` via Groq for the LLM grading, routing, and tool generation since it's blazingly fast and free.
- **HuggingFace Embeddings**: We use `all-MiniLM-L6-v2` to embed our local documents so we don't rack up OpenAI embedding costs.
- **FAISS**: A simple, local, in-memory vector store for our documents.

---

## 🚀 How to run it locally

1. **Clone the repo and enter the directory.**

2. **Set up your environment variables.**
   Create a `.env` file in the root directory (you can copy `.env.example` if I added one) and add your keys:
   ```env
   GROQ_API_KEY="your_groq_api_key_here"
   # Optional: LANGCHAIN_API_KEY="your_langsmith_key" for tracing
   ```

3. **Install the dependencies.**
   I highly recommend using a virtual environment.
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the agent!**
   You can now interact with the agent via a beautiful web interface.
   ```bash
   streamlit run app.py
   ```

## Folder Structure
- `/src`: Contains the core agent logic (`agent.py`), the vector store setup (`vector_store.py`), and the tools (`tools.py`).
- `/data`: This is where the mock Apple 10-K text file lives (and where the local FAISS index will be generated).
- `main.py`: The entry point script that compiles the LangGraph app and tests queries.

Feel free to fork it, swap out the mock 10-K for a real PDF loader, or plug in your own tools!
