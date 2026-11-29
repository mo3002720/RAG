import sqlite3
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM

app = FastAPI()

embedding_func = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vector_store = Chroma(collection_name="rag_collection", persist_directory="./chroma_db", embedding_function=embedding_func)
llm = OllamaLLM(model="llama3")

conn = sqlite3.connect("chat_history.db", check_same_thread=False)
cursor = conn.cursor()
cursor.execute("CREATE TABLE IF NOT EXISTS sessions (session_id TEXT PRIMARY KEY, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)")
cursor.execute("CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, user_message TEXT, bot_response TEXT, retrieved_context TEXT, FOREIGN KEY(session_id) REFERENCES sessions(session_id))")
conn.commit()

class DocumentRequest(BaseModel):
    text: str
    doc_id: str

class QueryRequest(BaseModel):
    question: str

class ChatRequest(BaseModel):
    session_id: str
    question: str

def build_prompt(context: str, question: str, history: str = "") -> str:
    return (
        "Role: You are a strict document assistant.\n"
        "Instructions: Answer the question using ONLY the provided context. "
        "If the answer is not in the context, reply exactly with: I don't know based on the provided documents.\n\n"
        "Example:\n"
        "Context: The office opens at 9 AM.\n"
        "Question: What is the CEO's name?\n"
        "Answer: I don't know based on the provided documents.\n\n"
        f"Chat History:\n{history}\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )

def call_llm(prompt: str) -> str:
    try:
        return llm.invoke(prompt)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"LLM service unavailable. Make sure Ollama is running and llama3 is pulled. Error: {str(e)}")

@app.post("/index")
def index_document(doc: DocumentRequest):
    vector_store.add_texts(texts=[doc.text], ids=[doc.doc_id], metadatas=[{"source": doc.doc_id}])
    return {"success": True, "message": f"Document {doc.doc_id} indexed."}

@app.post("/search")
def search_document(query: QueryRequest):
    docs = vector_store.similarity_search(query.question, k=3)
    results = [{"source": d.metadata.get("source", "unknown"), "content": d.page_content} for d in docs]
    return {"success": True, "documents": results}

@app.post("/ask")
def ask_llm(query: QueryRequest):
    docs = vector_store.similarity_search(query.question, k=3)
    if not docs:
        return {"success": True, "answer": "I don't know based on the provided documents.", "sources": []}
    
    context = "\n---\n".join([d.page_content for d in docs])
    sources = list(set([d.metadata.get("source", "unknown") for d in docs]))
    prompt = build_prompt(context=context, question=query.question)
    answer = call_llm(prompt)
    return {"success": True, "answer": answer, "sources": sources}

@app.post("/chat")
def chat_with_rag(req: ChatRequest):
    cursor.execute("INSERT OR IGNORE INTO sessions (session_id) VALUES (?)", (req.session_id,))
    cursor.execute("SELECT user_message, bot_response FROM messages WHERE session_id = ? ORDER BY id ASC", (req.session_id,))
    rows = cursor.fetchall()
    history = "\n".join([f"User: {r[0]}\nAssistant: {r[1]}" for r in rows])

    docs = vector_store.similarity_search(req.question, k=3)
    if not docs:
        answer = "I don't know based on the provided documents."
        context = ""
        sources = []
    else:
        context = "\n---\n".join([d.page_content for d in docs])
        sources = list(set([d.metadata.get("source", "unknown") for d in docs]))
        prompt = build_prompt(context=context, question=req.question, history=history)
        answer = call_llm(prompt)

    cursor.execute(
        "INSERT INTO messages (session_id, user_message, bot_response, retrieved_context) VALUES (?, ?, ?, ?)",
        (req.session_id, req.question, answer, context)
    )
    conn.commit()
    return {"success": True, "session_id": req.session_id, "answer": answer, "sources": sources}

@app.get("/history/{session_id}")
def get_history(session_id: str):
    cursor.execute("SELECT user_message, bot_response, retrieved_context FROM messages WHERE session_id = ? ORDER BY id ASC", (session_id,))
    rows = cursor.fetchall()
    history = [{"user": r[0], "assistant": r[1], "context": r[2]} for r in rows]
    return {"success": True, "session_id": session_id, "history": history}