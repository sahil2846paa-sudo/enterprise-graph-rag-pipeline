import os
import shutil
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from app.services.query import query_rag, query_rag_stream
from app.services.ingest import process_and_ingest
from app.services.graph import get_graph_data

# --- Lifespan Manager to Warm Up Models on Startup ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[INFO] Warming up models and initializing services...")
    try:
        # Pre-warm local embedder with a dummy call so the first user query is instant
        query_rag("warmup", top_k=1)
        print("[INFO] Services and local models warm and ready!")
    except Exception as e:
        print(f"[WARNING] Warmup failed: {e}")
    yield
    print("[INFO] Shutting down application...")

app = FastAPI(title="Enterprise Graph-RAG API", version="1.0.0", lifespan=lifespan)

class QueryRequest(BaseModel):
    query: str
    history: list = []
    top_k: int = 5

class QueryResponse(BaseModel):
    query: str
    answer: str
    context: str = ""

@app.get("/")
def health_check():
    return {"status": "online", "message": "Enterprise Graph-RAG Service Running"}

@app.post("/query", response_model=QueryResponse)
@app.post("/chat", response_model=QueryResponse)
def handle_chat(request: QueryRequest):
    try:
        result = query_rag(request.query, top_k=request.top_k)
        
        if isinstance(result, tuple):
            answer, context = result
        else:
            answer, context = result, "Context retrieved successfully from Pinecone/Neo4j."

        return QueryResponse(
            query=request.query,
            answer=answer,
            context=context
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# --- Real-Time Token Streaming Endpoint ---
@app.post("/query-stream")
def handle_chat_stream(request: QueryRequest):
    """Streams response tokens from Gemini using query_rag_stream."""
    try:
        return StreamingResponse(
            query_rag_stream(question=request.query, history=request.history, top_k=request.top_k),
            media_type="text/plain"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# --- Graph Visualization Endpoint ---
@app.get("/graph-data")
def fetch_graph():
    """Exposes NetworkX graph structure for Streamlit UI visualization."""
    try:
        return get_graph_data()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ingest")
async def ingest_file_endpoint(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    upload_dir = "data"
    os.makedirs(upload_dir, exist_ok=True)
    file_path = os.path.join(upload_dir, file.filename)

    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        background_tasks.add_task(process_and_ingest)

        return {
            "status": "success",
            "message": f"Successfully uploaded '{file.filename}'. Ingestion started in background.",
            "file_path": file_path
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")