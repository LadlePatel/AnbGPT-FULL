# PLAN TO BE LIKE THIS
    [User]
    |
    v
    [Frontend (React / Streamlit)]
    |
    |---> [Firebase Auth (login)]
    |         |
    |         v
    |     [ID Token + User ID]
    |
    v
    [Backend (FastAPI / Flask)]
    |
    |---> [Verify Firebase Token]
    |         |
    |         v
    |     [Extract User ID]
    |
    |---> [Session / Search Tracker (Redis / Dict)]
    |         |
    |         v
    |   [Track 3 searches per day per user]
    |
    |---> [Query Classifier (Router)]
                |
                |---> If ❓ General QnA
                |         |
                |         v
                |     [Mistral (Ollama) - General Answer]
                |
                |---> If 📄 PDF-based RAG
                |         |
                |         v
                |     [RAG Engine]
                |         |
                |         |---> [PDF Chunker + Embedder]
                |         |---> [Pinecone Vector Store]
                |         |         |
                |         |         v
                |         |   [Stored embeddings]
                |         |
                |         |---> [Similarity Search (filtered)]
                |         |
                |         |---> [CrewAI Extractor (Optional - exact law)]
                |
                |---> If 🌍 Web Search Question
                        |
                        |---> [Check quota (3 searches/day)]
                        |---> [SerpAPI / Google Search API]
    |
    |---> [Combine: RAG Contexts + Google Results (if any)]
    |
    |---> [LangChain Prompt Builder (Templates)]
    |
    v
    [Mistral (Ollama) API (Docker/VM)]
    |
    v
    [Answer Generated → Send to Frontend]
