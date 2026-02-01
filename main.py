"""
Main entry point for RAG chat system
"""
import sys
from pathlib import Path
import os
import dotenv
dotenv.load_dotenv()
import chromadb
api_key = os.getenv("GOOGLE_API_KEY")
sys.path.insert(0, str(Path(__file__).parent))
from src.runtime.chat_engine import ChatEngine
from src.config import (
    CHROMA_DB_PATH, COLLECTION_NAME, EMBEDDING_MODEL,
    TOP_K, TEMPERATURE, MAX_OUTPUT_TOKENS, DEFAULT_MODEL , DATA_DIR
)



    
# Configuration
config = {
        "collection_name": COLLECTION_NAME,
        "persist_directory": str(CHROMA_DB_PATH),
        "embedding_model": EMBEDDING_MODEL,
        "model_name": DEFAULT_MODEL,
        "temperature": TEMPERATURE,
        "max_output_tokens": MAX_OUTPUT_TOKENS
    }
    
   
engine = ChatEngine(api_key=api_key, config=config)
response = engine.chat("Which service bundle is best for small businesses?")
print("Response:", response)
        
   

