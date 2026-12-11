import time
from google import genai
from google.genai import types
from pinecone.grpc import PineconeGRPC as Pinecone  # Fast gRPC connection
from sentence_transformers import SentenceTransformer
from app.core.config import settings

# --- Import Knowledge Graph query helper ---
from app.services.graph import query_graph_context

# ------------------------------------------------------------------
# 1. Initialize Clients & Models Global Instances
# ------------------------------------------------------------------

client = genai.Client(api_key=settings.GEMINI_API_KEY)
local_model = SentenceTransformer("all-MiniLM-L6-v2")

pc = Pinecone(api_key=settings.PINECONE_API_KEY)
PINECONE_HOST_URL = getattr(
    settings, 
    "PINECONE_HOST", 
    "https://enterprise-rag-index-6j28l06.svc.aped-4627-b74a.pinecone.io"
)
index = pc.Index(host=PINECONE_HOST_URL)


def get_target_models():
    """Returns active standard Gemini generation model aliases with fallbacks."""
    return [
        "gemini-3.8-flash",
        "gemini-3.7-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash"
        
        
    ]


def build_rag_prompt(question: str, history: list = None, top_k: int = 5):
    """Helper function to perform hybrid retrieval and construct multi-turn prompt."""
    start_time = time.time()
    print(f"\n[DEBUG] 1. Received Question: {question}")

    # 1. Embed user question locally
    print("[DEBUG] 2. Generating embedding via local HuggingFace model...")
    t0 = time.time()
    query_vector = local_model.encode(question).tolist()
    print(f"[DEBUG] -> Embedding generated in {round(time.time() - t0, 2)}s")

    # 2. Search Pinecone Vector Index
    print("[DEBUG] 3. Querying Pinecone index...")
    t1 = time.time()
    search_response = index.query(
        vector=query_vector,
        top_k=top_k,
        include_metadata=True
    )
    print(f"[DEBUG] -> Pinecone search completed in {round(time.time() - t1, 2)}s")

    # 3. Combine Vector Context Chunks
    context_chunks = [
        match["metadata"]["text"] 
        for match in search_response.get("matches", [])
        if "metadata" in match and "text" in match["metadata"]
    ]
    vector_context = "\n\n---\n\n".join(context_chunks) if context_chunks else "No relevant document passages found."

    # 4. Search Knowledge Graph Context
    print("[DEBUG] 4. Querying NetworkX Knowledge Graph...")
    t_graph = time.time()
    query_terms = question.split()
    graph_facts = query_graph_context(query_terms)
    graph_context = "\n".join(graph_facts) if graph_facts else "No direct entity graph relationships found."
    print(f"[DEBUG] -> Knowledge Graph query completed in {round(time.time() - t_graph, 2)}s (Found {len(graph_facts)} facts)")

    # 5. Format Conversation History (Last 3 turns)
    formatted_history = ""
    if history:
        for msg in history[-6:]:
            role = "User" if msg.get("role") == "user" else "Assistant"
            formatted_history += f"{role}: {msg.get('content')}\n"

    # 6. Construct Hybrid Graph-RAG Prompt with Memory
    prompt = f"""You are an enterprise knowledge assistant.
    1. Base your core answer on the provided Knowledge Graph Relationships and Context Passages below.
    2. Consider the Conversation History to understand follow-up questions or broad references.
    3. Combine entity relationships with textual passages to deliver a structured, well-reasoned answer.
    4. If context provides limited detail, clearly summarize what the document says FIRST, then briefly supplement using general knowledge.
    5. Clearly state when additional information comes from general knowledge rather than document context.

### Conversation History:
{formatted_history if formatted_history else "No prior chat context."}

### Knowledge Graph Relationships:
{graph_context}

### Context Passages:
{vector_context}

### User Question:
{question}

### Answer:
"""
    return prompt, vector_context, start_time


def query_rag(question: str, history: list = None, top_k: int = 5):
    """Standard non-streaming generation endpoint with chat memory and retry logic."""
    prompt, vector_context, start_time = build_rag_prompt(question, history, top_k)
    models_to_try = get_target_models()
    last_error = None

    for model_name in models_to_try:
        max_retries = 3
        backoff_delay = 2.0
        
        for attempt in range(max_retries):
            try:
                print(f"[DEBUG] 5. Calling generation model: '{model_name}' (Attempt {attempt + 1})...")
                t2 = time.time()
                
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt
                )
                print(f"[DEBUG] 6. Successfully generated answer using '{model_name}' in {round(time.time() - t2, 2)}s!")
                print(f"[DEBUG] -> Total execution time: {round(time.time() - start_time, 2)}s")
                return response.text, vector_context
            except Exception as e:
                last_error = e
                error_str = str(e)
                print(f"[ERROR] Model '{model_name}' attempt {attempt + 1} failed: {e}")
                
                if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                    if attempt < max_retries - 1:
                        print(f"[INFO] Rate limited on '{model_name}'. Waiting {backoff_delay}s...")
                        time.sleep(backoff_delay)
                        backoff_delay *= 2
                    else:
                        print(f"[WARNING] Quota exhausted for model '{model_name}'. Trying next model in pool...")
                        break
                else:
                    break

    raise RuntimeError(f"Gemini API Error: {last_error}")


def query_rag_stream(question: str, history: list = None, top_k: int = 5):
    """Generator function for real-time token streaming with robust rate limit retry."""
    prompt, _, start_time = build_rag_prompt(question, history, top_k)
    models_to_try = get_target_models()
    last_error = None

    for model_name in models_to_try:
        max_retries = 3
        backoff_delay = 2.0
        
        for attempt in range(max_retries):
            try:
                print(f"[DEBUG] 5. Streaming generation from model: '{model_name}' (Attempt {attempt + 1})...")
                t2 = time.time()

                # Step 1: Initialize stream request
                response_stream = client.models.generate_content_stream(
                    model=model_name,
                    contents=prompt
                )

                # Step 2: Buffer first chunk to verify stream connection
                stream_iterator = iter(response_stream)
                first_chunk = next(stream_iterator, None)

                if first_chunk and first_chunk.text:
                    yield first_chunk.text

                # Step 3: Stream remaining chunks
                for chunk in stream_iterator:
                    if chunk.text:
                        yield chunk.text

                print(f"[DEBUG] 6. Completed stream in {round(time.time() - t2, 2)}s!")
                print(f"[DEBUG] -> Total execution time: {round(time.time() - start_time, 2)}s")
                return

            except StopIteration:
                return
            except Exception as e:
                last_error = e
                error_str = str(e)
                print(f"[ERROR] Model '{model_name}' streaming attempt {attempt + 1} failed: {e}")
                
                if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                    if attempt < max_retries - 1:
                        print(f"[INFO] Rate limit encountered. Sleeping {backoff_delay}s before retrying...")
                        time.sleep(backoff_delay)
                        backoff_delay *= 2
                    else:
                        print(f"[WARNING] Quota exhausted for '{model_name}'. Switching to fallback model...")
                        break
                else:
                    break

    yield f"[System Notice: The API is experiencing high demand across model endpoints. Please wait a moment and try again.]"