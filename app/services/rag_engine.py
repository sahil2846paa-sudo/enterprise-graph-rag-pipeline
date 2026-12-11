import time
import google.generativeai as genai
from pinecone import Pinecone
from app.core.config import settings

genai.configure(api_key=settings.GEMINI_API_KEY)

class RAGEngine:
    def __init__(self):
        self.pc = Pinecone(api_key=settings.PINECONE_API_KEY)
        self.index_name = settings.PINECONE_INDEX_NAME
        
        # Stable production model with a standard daily free-tier quota
        self.model_name = "gemini-3.8-flash"
        self.model = genai.GenerativeModel(self.model_name)

    def generate_rag_response(self, user_query: str, context: str) -> str:
        prompt = f"""
        You are an Enterprise Graph-RAG AI assistant. Answer the user's question accurately using ONLY the provided context below.
        
        Context:
        {context}
        
        Question: {user_query}
        Answer:
        """
        
        max_retries = 3
        backoff_delay = 2.0

        for attempt in range(max_retries):
            try:
                # Use self.model initialized with gemini-3.8-flash
                response = self.model.generate_content(prompt)
                return response.text
            except Exception as e:
                error_str = str(e)
                print(f"[RAGEngine Error] Attempt {attempt + 1} failed: {e}")
                
                # Check for rate limits and retry with exponential backoff
                if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                    if attempt < max_retries - 1:
                        time.sleep(backoff_delay)
                        backoff_delay *= 2
                    else:
                        return "System message: API rate limit reached. Please wait a moment and try again."
                else:
                    return f"System message: Unable to process LLM request ({error_str}). Please try again."

rag_engine = RAGEngine()