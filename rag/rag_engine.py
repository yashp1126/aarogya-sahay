import chromadb
from sentence_transformers import SentenceTransformer
# 1. CHANGE THIS: Import ChatGroq instead of ChatOpenAI
from langchain_groq import ChatGroq 
import os
from dotenv import load_dotenv

load_dotenv()
# --- INITIALIZE THE GROQ LLM ---
# Replace with your actual key and preferred model (e.g., llama-3.3-70b-versatile)
llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.1-8b-instant",
    temperature=0.1
)

# ---------------------------
# Load embedding model
# ---------------------------
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# ---------------------------
# Connect to existing Chroma DB
# ---------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

VECTOR_DB_PATH = os.path.join(BASE_DIR, "data", "vector_store")

client = chromadb.PersistentClient(path=VECTOR_DB_PATH)
collection = client.get_collection("pdf_documents")

# ---------------------------
# Retriever
# ---------------------------
def retrieve(query, top_k=5):
    query_embedding = embedding_model.encode([query])[0]
    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=top_k
    )
    return results["documents"][0]

# ---------------------------
# Simple RAG
# ---------------------------
def simple_rag(query,patient_context):
    docs = retrieve(query)
    context = "\n\n".join(docs)

    prompt = f"""
Use the following context to answer the question.

Patient profile:
{patient_context}
Context:
{context}

Question:
{query}

Answer:
"""

    # This call now goes to Groq's super-fast servers!
    response = llm.invoke(prompt)
    return response.content