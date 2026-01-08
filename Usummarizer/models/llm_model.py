import os
from langchain_google_genai import GoogleGenerativeAI

def get_llm_model(api_key, model_name="gemini-1.5-flash-latest", temperature=0.2):
    """Return a GoogleGenerativeAI LLM instance."""
    os.environ["GOOGLE_API_KEY"] = api_key
    return GoogleGenerativeAI(model=model_name, temperature=temperature)