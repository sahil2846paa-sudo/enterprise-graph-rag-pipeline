import time
import os
import re
import pypdf
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from app.core.config import settings
from app.services.graph_engine import neo4j_service

# Import Knowledge Graph entity extraction functions
from app.services.graph import extract_entities_and_relations, add_triples_to_graph

# Initialize Pinecone
pc = Pinecone(api_key=settings.PINECONE_API_KEY)
index = pc.Index(settings.PINECONE_INDEX_NAME)

# Load Local Embedding Model (~90MB download on first run)
print("Loading local embedding model...")
local_model = SentenceTransformer("all-MiniLM-L6-v2")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(BASE_DIR, "data")


def clean_extracted_text(text: str) -> str:
    """Removes broken unicode artifacts and cleans whitespace."""
    if not text:
        return ""
    text = text.encode("ascii", "ignore").decode("utf-8")
    text = re.sub(r'[ \t]+', ' ', text)
    return text.strip()


def embed_batch_local(chunk_batch):
    """Generates embeddings locally on CPU with zero rate limits or quotas."""
    embeddings = local_model.encode(chunk_batch, show_progress_bar=False)
    return embeddings.tolist()


def process_and_ingest():
    if not os.path.exists(DATA_DIR):
        print(f"Data directory not found at {DATA_DIR}")
        return

    files = [f for f in os.listdir(DATA_DIR) if f.endswith(".pdf")]
    if not files:
        print(f"No PDF files found in '{DATA_DIR}'.")
        return

    for file_name in files:
        file_path = os.path.join(DATA_DIR, file_name)
        print(f"\nProcessing {file_name}...")
        
        # 1. Read & Clean PDF Text
        reader = pypdf.PdfReader(file_path)
        full_text = ""
        for page in reader.pages:
            text = page.extract_text()
            if text:
                cleaned_text = clean_extracted_text(text)
                if cleaned_text:
                    full_text += cleaned_text + "\n\n"

        if not full_text.strip():
            print(f"Warning: No extractable text in {file_name}")
            continue

        # 2. Store in Neo4j (Metadata Node)
        print("Storing document node in Neo4j...")
        try:
            neo4j_query = """
            MERGE (d:Document {name: $doc_name})
            SET d.processed = true
            RETURN d
            """
            neo4j_service.execute_query(neo4j_query, {"doc_name": file_name})
        except Exception as e:
            print(f"[Warning] Neo4j logging skipped/failed: {e}")

        # 3. Chunk text into 1,000-character segments
        print("Generating local 384-dim embeddings and extracting Knowledge Graph triples...")
        chunk_size = 1000
        overlap = 100
        chunks = []
        for i in range(0, len(full_text), chunk_size - overlap):
            chunks.append(full_text[i:i + chunk_size])

        # --- OPTIMIZED: Batch Knowledge Graph Triple Extraction ---
        # Instead of calling LLM 721 times, group 6 chunks (~5,000 characters) into 1 call.
        GRAPH_BATCH_SIZE = 6
        total_chunks = len(chunks)
        
        for i in range(0, total_chunks, GRAPH_BATCH_SIZE):
            batch = chunks[i : i + GRAPH_BATCH_SIZE]
            combined_batch_text = "\n---\n".join(batch)
            
            # Skip tiny batches with low character count
            if len(combined_batch_text.strip()) < 100:
                continue

            current_batch_num = (i // GRAPH_BATCH_SIZE) + 1
            total_batches = (total_chunks + GRAPH_BATCH_SIZE - 1) // GRAPH_BATCH_SIZE
            print(f"[Graph] Extracting entities from batch {current_batch_num}/{total_batches} (Chunks {i + 1}-{min(i + GRAPH_BATCH_SIZE, total_chunks)}/{total_chunks})...")

            try:
                triples = extract_entities_and_relations(combined_batch_text)
                if triples:
                    add_triples_to_graph(triples)
            except Exception as e:
                print(f"[Warning] Failed to extract triples for batch {current_batch_num}: {e}")
                # Wait briefly if an error occurs before continuing
                time.sleep(2)

            # Small 1-second delay between batches to respect Requests Per Minute (RPM) limits
            time.sleep(1.0)

        # 4. Generate Embeddings & Push to Pinecone
        vectors = []
        embed_batch_size = 64

        for i in range(0, len(chunks), embed_batch_size):
            chunk_batch = chunks[i:i + embed_batch_size]
            embeddings = embed_batch_local(chunk_batch)
            
            for idx, embedding in enumerate(embeddings):
                global_idx = i + idx
                vectors.append({
                    "id": f"{file_name}-chunk-{global_idx}",
                    "values": embedding,
                    "metadata": {
                        "text": chunk_batch[idx],
                        "document": file_name
                    }
                })

        # 5. Push Vectors to Pinecone
        pinecone_batch_size = 100
        for i in range(0, len(vectors), pinecone_batch_size):
            batch = vectors[i:i + pinecone_batch_size]
            index.upsert(vectors=batch)
            
        print(f"Successfully ingested {len(vectors)} clean chunks & Knowledge Graph triples from {file_name}!")


if __name__ == "__main__":
    process_and_ingest()