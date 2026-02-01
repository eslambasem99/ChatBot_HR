"""
Configuration for RAG system
"""
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
INDEX_DIR = PROJECT_ROOT / "index"
CHROMA_DB_PATH = INDEX_DIR / "chroma_db"
METADATA_PATH = INDEX_DIR / "metadata.json"

# Indexing settings
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
COLLECTION_NAME = "documents"

# Runtime settings
TOP_K = 5
TEMPERATURE = 0.7
MAX_OUTPUT_TOKENS = 2048

# POE API settings
DEFAULT_MODEL = "gemini-2.5-pro"