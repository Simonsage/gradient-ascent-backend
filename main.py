"""
Gradient Ascent Backend – FastAPI server with:
- Vector memory (ChromaDB + HuggingFace embeddings + fallbacks)
- PDF document ingestion & retrieval (RAG)
- Agent endpoint /chat
- /upload-pdf, /clear-pdf endpoints
- Session‑based conversation history (/sessions, /session/{id})
"""
import os
from io import BytesIO
from pypdf import PdfReader
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import chromadb
from chromadb.utils import embedding_functions as ef
from sklearn.feature_extraction.text import HashingVectorizer
from agent import run_agent

load_dotenv()

app = FastAPI(title="Gradient Ascent", version="1.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ───────── Robust Embedding Function (HuggingFace → Gemini → Local) ─────────
class RobustEmbeddingFunction(ef.EmbeddingFunction):
    def __init__(self):
        super().__init__()
        self.backend = self._init_backend()

    def _init_backend(self):
        # 1. HuggingFace sentence-transformers
        try:
            hf = ef.SentenceTransformerEmbeddingFunction(
                model_name="all-MiniLM-L6-v2",
                device="cpu",
            )
            hf(["test"])
            print("✅ Embedding backend: HuggingFace (all-MiniLM-L6-v2)")
            return ("huggingface", hf)
        except Exception as e:
            print(f"⚠️ HuggingFace embedding unavailable: {e}")

        # 2. Google Gemini (if API key set)
        gemini_key = os.getenv("GEMINI_API_KEY")
        if gemini_key:
            for model in ["models/embedding-001", "models/text-embedding-004"]:
                try:
                    ge = ef.GoogleGenerativeAiEmbeddingFunction(
                        api_key=gemini_key,
                        model_name=model,
                    )
                    ge(["test"])
                    print(f"✅ Embedding backend: Gemini ({model})")
                    return ("gemini", ge)
                except Exception:
                    continue
            print("⚠️ Gemini embedding failed, falling back to local hashing.")

        # 3. Local HashingVectorizer (always works)
        local = _LocalHashingEmbeddingFunction()
        print("✅ Embedding backend: local HashingVectorizer")
        return ("local", local)

    def name(self) -> str:
        return "robust_multi_fallback"

    def __call__(self, texts: list[str]) -> list[list[float]]:
        _, backend = self.backend
        return backend(texts)


class _LocalHashingEmbeddingFunction:
    def __init__(self, n_features=384):
        self.vectorizer = HashingVectorizer(n_features=n_features, alternate_sign=False)

    def __call__(self, texts: list[str]) -> list[list[float]]:
        return self.vectorizer.transform(texts).toarray().tolist()


# ───────── ChromaDB Memory & PDF Collections ─────────
chroma_client = chromadb.Client()
embedder = RobustEmbeddingFunction()

chat_collection = chroma_client.get_or_create_collection(
    name="chat_memory",
    embedding_function=embedder,
)

pdf_collection = chroma_client.get_or_create_collection(
    name="pdf_documents",
    embedding_function=embedder,
)


# ───────── Helper: chunk text into smaller pieces ─────────
def chunk_text(text: str, chunk_size=500, overlap=100) -> list[str]:
    """Split text into overlapping chunks of ~500 characters."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


# ───────── Request / Response models ─────────
class ChatRequest(BaseModel):
    query: str
    document_id: str | None = None          # optional PDF context
    session_id: str = "default"             # conversation session identifier


class ChatResponse(BaseModel):
    answer: str
    confidence: float


# ───────── /chat endpoint (with optional PDF context) ─────────
@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest):
    try:
        # 1. Retrieve relevant chat history (within the same session)
        all_items = chat_collection.get(include=["metadatas", "documents"])
        chat_context = ""
        for doc, meta in zip(all_items["documents"], all_items["metadatas"]):
            if meta.get("session_id") == req.session_id:
                # use the most recent exchange as context (last one is fine)
                chat_context = doc

        # 2. If a PDF document is active, retrieve relevant chunks
        pdf_context = ""
        if req.document_id:
            pdf_results = pdf_collection.query(
                query_texts=[req.query],
                n_results=3,
                where={"document_id": req.document_id}
            )
            if pdf_results["documents"] and pdf_results["documents"][0]:
                pdf_chunks = pdf_results["documents"][0]
                pdf_context = "Relevant document excerpts:\n" + "\n---\n".join(pdf_chunks) + "\n\n"

        # 3. Build the full prompt
        parts = []
        if pdf_context:
            parts.append(pdf_context)
        if chat_context:
            parts.append(f"Previous conversation context:\n{chat_context}")
        parts.append(f"User: {req.query}")
        full_prompt = "\n\n".join(parts)

        # 4. Run the agent
        answer = run_agent(full_prompt)

        # 5. Confidence heuristic
        confidence = 0.9
        if "http" in answer:
            confidence = 0.95

        # 6. Save exchange with session metadata
        new_id = str(len(all_items["ids"]))
        chat_collection.add(
            documents=[f"User: {req.query}\nAssistant: {answer}"],
            metadatas=[{"session_id": req.session_id}],
            ids=[new_id],
        )

        return ChatResponse(answer=answer, confidence=confidence)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ───────── /upload-pdf ─────────────────────────────────────
@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are accepted.")

    try:
        contents = await file.read()
        pdf_reader = PdfReader(BytesIO(contents))
        full_text = ""
        for page in pdf_reader.pages:
            text = page.extract_text()
            if text:
                full_text += text + "\n"

        if not full_text.strip():
            raise HTTPException(400, "Could not extract text from the PDF.")

        import time
        document_id = f"{file.filename}_{int(time.time())}"

        chunks = chunk_text(full_text)
        ids = [f"{document_id}_chunk_{i}" for i in range(len(chunks))]
        metadatas = [{"document_id": document_id, "filename": file.filename} for _ in chunks]

        existing = pdf_collection.get(where={"document_id": document_id})
        if existing["ids"]:
            pdf_collection.delete(ids=existing["ids"])

        pdf_collection.add(documents=chunks, ids=ids, metadatas=metadatas)

        return {"document_id": document_id, "filename": file.filename, "chunks": len(chunks)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ───────── /clear-pdf ──────────────────────────────────────
@app.post("/clear-pdf")
async def clear_pdf(document_id: str):
    try:
        existing = pdf_collection.get(where={"document_id": document_id})
        if existing["ids"]:
            pdf_collection.delete(ids=existing["ids"])
        return {"status": "ok", "message": f"Document {document_id} cleared."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ───────── Session History Endpoints ──────────────────────

@app.get("/sessions")
async def list_sessions():
    """
    Returns a list of all conversation sessions.
    Each entry contains `session_id` and `title` (first user message).
    """
    all_data = chat_collection.get(include=["metadatas", "documents"])
    sessions = {}
    for doc, meta in zip(all_data["documents"], all_data["metadatas"]):
        sid = meta.get("session_id", "default")
        if sid not in sessions:
            # Extract the first user message as title
            user_part = doc.split("\nAssistant:")[0].replace("User: ", "").strip()
            title = (user_part[:60] + "…") if len(user_part) > 60 else user_part
            sessions[sid] = {"session_id": sid, "title": title or "Untitled"}
    return list(sessions.values())


@app.get("/session/{session_id}")
async def get_session(session_id: str):
    """
    Returns all messages of a specific session as an ordered list.
    Each message has `role` ("user" or "assistant") and `content`.
    """
    all_data = chat_collection.get(include=["metadatas", "documents"])
    messages = []
    # Keep insertion order by using the numeric IDs
    for doc, meta, id_ in zip(
        all_data["documents"], all_data["metadatas"], all_data["ids"]
    ):
        if meta.get("session_id") == session_id:
            if "\nAssistant:" in doc:
                user_part, assistant_part = doc.split("\nAssistant:", 1)
                user_part = user_part.replace("User: ", "").strip()
                messages.append({"role": "user", "content": user_part})
                messages.append({"role": "assistant", "content": assistant_part.strip()})
    return {"session_id": session_id, "messages": messages}


# ───────── /reset ──────────────────────────────────────────
@app.post("/reset")
async def reset_memory(session_id: str | None = None):
    """
    Clears chat memory. If `session_id` is provided, only that session is deleted;
    otherwise all conversations are removed (global reset).
    """
    try:
        all_data = chat_collection.get(include=["metadatas"])
        if session_id:
            ids_to_delete = [
                id_
                for id_, meta in zip(all_data["ids"], all_data["metadatas"])
                if meta.get("session_id") == session_id
            ]
        else:
            ids_to_delete = all_data["ids"]

        if ids_to_delete:
            chat_collection.delete(ids=ids_to_delete)

        if session_id:
            return {"status": "ok", "message": f"Session '{session_id}' cleared."}
        return {"status": "ok", "message": "All chat memory cleared."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ───────── Run ─────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)