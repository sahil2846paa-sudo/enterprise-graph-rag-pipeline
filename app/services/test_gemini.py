from google import genai
from app.core.config import settings

# Initialize Client using the Google GenAI SDK
client = genai.Client(api_key=settings.GEMINI_API_KEY)

print("--- Checking Active API Key Models ---")

try:
    # List available models
    all_models = list(client.models.list())
    
    # Filter for models supporting generateContent
    gen_models = [
        m.name for m in all_models 
        if m.supported_actions and "generateContent" in m.supported_actions
    ]

    for m in gen_models:
        print("Available model:", m)

    if gen_models:
        # Prefer gemini-3.8-flash if available, otherwise fall back to the first available
        preferred_model = next((m for m in gen_models if "gemini-3.8-flash" in m), gen_models[0])
        test_model_name = preferred_model
        
        print(f"\nTesting generation with: {test_model_name}")
        
        res = client.models.generate_content(
            model=test_model_name,
            contents="Hello"
        )
        print("SUCCESS! Response:", res.text)
    else:
        print("No content-generation models found for this API Key.")

except Exception as e:
    print("FAILED:", str(e))