"""
Vector store builder for OFFLINE indexing
"""
from typing import List
from pathlib import Path
import json
from langchain.schema import Document
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VectorStoreBuilder:
    """Builds and persists vector store offline"""
    
    def __init__(self, collection_name: str, persist_directory: Path, 
                 embedding_model: str):
        """
        Initialize vector store builder
        
        Args:
            collection_name: Name of the collection
            persist_directory: Directory to persist data
            embedding_model: Name of the sentence transformer model
        """
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        
        # Create persist directory
        persist_directory.mkdir(parents=True, exist_ok=True)
        
        # Load embedding model
        logger.info(f"Loading embedding model: {embedding_model}")
        self.embedding_model = SentenceTransformer(embedding_model)
        logger.info("✅ Embedding model loaded")
        
        # Initialize ChromaDB
        self.client = chromadb.PersistentClient(
            path=str(persist_directory),
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Delete existing collection if exists
        try:
            self.client.delete_collection(name=collection_name)
            logger.info(f"Deleted existing collection: {collection_name}")
        except:
            pass
        
        # Create new collection
        self.collection = self.client.create_collection(name=collection_name)
        logger.info(f"✅ Created new collection: {collection_name}")
    
    def _get_embedding(self, text: str) -> List[float]:
        """Generate embedding for text"""
        embedding = self.embedding_model.encode(text, convert_to_tensor=False)
        return embedding.tolist()
    
    def build_index(self, chunks: List[Document]) -> dict:
        """
        Build and persist the vector index
        
        Args:
            chunks: List of document chunks
            
        Returns:
            Dictionary with build statistics
        """
        if not chunks:
            logger.error("No chunks provided for indexing")
            return {"success": False, "error": "No chunks"}
        
        logger.info(f"Building index with {len(chunks)} chunks...")
        
        try:
            # Prepare data
            texts = [chunk.page_content for chunk in chunks]
            metadatas = [chunk.metadata for chunk in chunks]
            ids = [f"doc_{i}" for i in range(len(chunks))]
            
            # Generate embeddings
            logger.info("Generating embeddings...")
            embeddings = [self._get_embedding(text) for text in texts]
            
            # Add to collection
            logger.info("Adding to ChromaDB collection...")
            self.collection.add(
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
                ids=ids
            )
            
            # Build metadata
            unique_sources = list(set([c.metadata.get('file_name', 'unknown') 
                                      for c in chunks]))
            
            metadata = {
                "total_chunks": len(chunks),
                "unique_sources": len(unique_sources),
                "sources": unique_sources,
                "embedding_model": str(self.embedding_model),
                "collection_name": self.collection_name
            }
            
            # Save metadata
            metadata_path = self.persist_directory.parent / "metadata.json"
            with open(metadata_path, "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False)
            
            logger.info(f"✅ Index built successfully!")
            logger.info(f"   Total chunks: {len(chunks)}")
            logger.info(f"   Unique sources: {len(unique_sources)}")
            logger.info(f"   Persist directory: {self.persist_directory}")
            
            return {
                "success": True,
                "total_chunks": len(chunks),
                "unique_sources": len(unique_sources),
                "sources": unique_sources
            }
            
        except Exception as e:
            logger.error(f"❌ Error building index: {str(e)}")
            return {"success": False, "error": str(e)}