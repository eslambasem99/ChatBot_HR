"""
Vector store module for RUNTIME retrieval (NO INDEXING)
"""
from typing import List, Optional
import chromadb
from chromadb.config import Settings
from langchain.schema import Document
import logging
from sentence_transformers import SentenceTransformer
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VectorStore:
    """Manages vector embeddings retrieval (runtime only)"""
    
    def __init__(self, collection_name: str, persist_directory: Path, 
                 embedding_model: str):
        """
        Initialize vector store (LOAD ONLY - NO BUILDING)
        
        Args:
            collection_name: Name of the collection
            persist_directory: Directory where index is persisted
            embedding_model: Name of the sentence transformer model
        """
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        
        # Validate index exists
        if not persist_directory.exists():
            raise FileNotFoundError(
                f"Index not found at {persist_directory}. "
                "Run 'python scripts/build_index.py' first."
            )
        
        # Load embedding model
        logger.info(f"Loading embedding model: {embedding_model}")
        self.embedding_model = SentenceTransformer(embedding_model)
        logger.info("✅ Embedding model loaded")
        
        # Load ChromaDB
        self.client = chromadb.PersistentClient(
            path=str(persist_directory),
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Load collection
        try:
            self.collection = self.client.get_collection(name=collection_name)
            count = self.collection.count()
            logger.info(f"✅ Loaded collection '{collection_name}' with {count} documents")
        except Exception as e:
            raise RuntimeError(
                f"Failed to load collection '{collection_name}': {str(e)}\n"
                "Run 'python scripts/build_index.py' to create the index."
            )
    
    def _get_embedding(self, text: str) -> List[float]:
        """Generate embedding for text"""
        try:
            embedding = self.embedding_model.encode(text, convert_to_tensor=False)
            return embedding.tolist()
        except Exception as e:
            logger.error(f"Error generating embedding: {str(e)}")
            raise
    
    def similarity_search(self, query: str, k: int = 3, 
                         filter_metadata: Optional[dict] = None) -> List[Document]:
        """
        Search for similar documents (RETRIEVAL ONLY)
        
        Args:
            query: Search query
            k: Number of results to return
            filter_metadata: Optional metadata filter
            
        Returns:
            List of similar documents
        """
        try:
            if self.collection.count() == 0:
                logger.warning("Collection is empty")
                return []
            
            logger.info(f"Searching for top {k} similar documents...")
            
            # Generate query embedding
            query_embedding = self._get_embedding(query)
            
            # Search parameters
            search_params = {
                "query_embeddings": [query_embedding],
                "n_results": min(k, self.collection.count())
            }
            
            if filter_metadata:
                search_params["where"] = filter_metadata
            
            # Search
            results = self.collection.query(**search_params)
            
            # Convert to Document objects
            documents = []
            if results['documents'] and results['documents'][0]:
                for i, doc in enumerate(results['documents'][0]):
                    metadata = results['metadatas'][0][i] if results['metadatas'] else {}
                    if results.get('distances'):
                        metadata['distance'] = results['distances'][0][i]
                    documents.append(Document(page_content=doc, metadata=metadata))
            
            logger.info(f"✅ Found {len(documents)} similar documents")
            return documents
            
        except Exception as e:
            logger.error(f"Error searching documents: {str(e)}")
            raise
    
    def get_collection_count(self) -> int:
        """Get number of documents in collection"""
        try:
            return self.collection.count()
        except Exception as e:
            logger.error(f"Error getting collection count: {str(e)}")
            return 0
    
    def get_all_sources(self) -> List[str]:
        """Get list of all unique source files"""
        try:
            if self.collection.count() == 0:
                return []
            
            results = self.collection.get()
            sources = set()
            
            if results['metadatas']:
                for metadata in results['metadatas']:
                    if 'file_name' in metadata:
                        sources.add(metadata['file_name'])
            
            return sorted(list(sources))
            
        except Exception as e:
            logger.error(f"Error getting sources: {str(e)}")
            raise