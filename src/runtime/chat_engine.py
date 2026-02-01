"""
Chat engine for RAG system (RUNTIME ONLY - NO DOCUMENT UPLOAD)
"""
from typing import List, Dict, Generator
from pathlib import Path
from .vector_store import VectorStore
from .llm_handler import LLMHandler
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ChatEngine:
    """
    Orchestrates RAG chat functionality (RETRIEVAL + GENERATION ONLY)
    
    """
    
    def __init__(self, api_key: str, config: dict):
        """
        Initialize chat engine
        
        Args:
            api_key: POE API key
            config: Configuration dictionary
        """
        # Validate index exists
        persist_dir = Path(config.get("persist_directory", "./chroma_db"))
        if not persist_dir.exists():
            raise FileNotFoundError(
                f"Index not found at {persist_dir}\n"
                "Run 'python scripts/build_index.py' to build the index first."
            )
        
        # Load vector store (READ ONLY)
        self.vector_store = VectorStore(
            collection_name=config.get("collection_name", "documents"),
            persist_directory=persist_dir,
            embedding_model=config.get("embedding_model", "all-MiniLM-L6-v2")
        )
        
        # Initialize LLM
        self.llm_handler = LLMHandler(
            api_key=api_key,
            model_name=config.get("model_name", "gemini-2.5-pro"),
            temperature=config.get("temperature", 0.7),
            max_output_tokens=config.get("max_output_tokens", 2048)
        )
        
        self.chat_history: List[Dict] = []
        
        doc_count = self.vector_store.get_collection_count()
        sources = self.vector_store.get_all_sources()
        
        logger.info("✅ Chat engine initialized")
        logger.info(f"   Documents: {doc_count}")
        logger.info(f"   Sources: {len(sources)}")
    
    def chat(self, query: str, use_history: bool = True, 
             k: int = 5, include_sources: bool = True) -> Dict:
        """
        Process chat query (RETRIEVAL + GENERATION)
        
        Args:
            query: User query
            use_history: Whether to use chat history
            k: Number of documents to retrieve
            include_sources: Whether to include source information
            
        Returns:
            Response dictionary with answer and sources
        """
        try:
            # Retrieve relevant documents
            relevant_docs = self.vector_store.similarity_search(query, k=k)
            
            if not relevant_docs:
                return {
                    "answer": "عذراً، لم أجد معلومات ذات صلة بسؤالك في المستندات المتاحة.",
                    "sources": [],
                    "context": ""
                }
            
            # Build context with sources
            context_parts = []
            sources_info = []
            
            for i, doc in enumerate(relevant_docs, 1):
                source_name = doc.metadata.get('file_name', 'مصدر غير معروف')
                content = doc.page_content
                
                context_parts.append(f"[المصدر {i}: {source_name}]\n{content}")
                
                sources_info.append({
                    "source": source_name,
                    "content_preview": content[:200] + "..." if len(content) > 200 else content
                })
            
            context = "\n\n".join(context_parts)
            
            # Get chat history if needed
            chat_history = self.chat_history if use_history else None
            
            # Generate response
            response = self.llm_handler.generate_with_retrieved_docs(
                prompt=query,
                documents=relevant_docs,
                chat_history=chat_history
            )
            
            # Update chat history
            if use_history:
                self.chat_history.append({"role": "user", "content": query})
                self.chat_history.append({"role": "assistant", "content": response})
            
            result = {
                "answer": response,
                "query": query
            }
            
            if include_sources:
                result["sources"] = sources_info
                result["context"] = context
            
            logger.info(f"✅ Generated response (history: {use_history})")
            return result
            
        except Exception as e:
            logger.error(f"❌ Error in chat: {str(e)}")
            return {
                "answer": f"عذراً، حدث خطأ: {str(e)}",
                "sources": [],
                "context": "",
                "error": str(e)
            }
    
    def chat_stream(self, query: str, use_history: bool = True, 
                   k: int = 5) -> Generator[str, None, None]:
        """
        Process chat query with streaming response
        
        Args:
            query: User query
            use_history: Whether to use chat history
            k: Number of documents to retrieve
            
        Yields:
            Response text chunks
        """
        try:
            relevant_docs = self.vector_store.similarity_search(query, k=k)
            
            if not relevant_docs:
                yield "عذراً، لم أجد معلومات ذات صلة بسؤالك."
                return
            
            chat_history = self.chat_history if use_history else None
            
            full_response = ""
            for chunk in self.llm_handler.generate_response_stream(
                prompt=query,
                context=None,
                chat_history=chat_history
            ):
                full_response += chunk
                yield chunk
            
            if use_history:
                self.chat_history.append({"role": "user", "content": query})
                self.chat_history.append({"role": "assistant", "content": full_response})
            
        except Exception as e:
            logger.error(f"❌ Error in chat_stream: {str(e)}")
            yield f"عذراً، حدث خطأ: {str(e)}"
    
    def clear_chat_history(self) -> None:
        """Clear chat history"""
        self.chat_history = []
        logger.info("✅ Cleared chat history")
    
    def get_chat_history(self) -> List[Dict]:
        """Get current chat history"""
        return self.chat_history.copy()
    
    def get_document_count(self) -> int:
        """Get number of indexed documents"""
        return self.vector_store.get_collection_count()
    
    def search_documents(self, query: str, k: int = 5) -> List[Dict]:
        """
        Search documents without generating a response
        
        Args:
            query: Search query
            k: Number of results
            
        Returns:
            List of matching documents
        """
        try:
            docs = self.vector_store.similarity_search(query=query, k=k)
            
            results = []
            for doc in docs:
                results.append({
                    "content": doc.page_content,
                    "source": doc.metadata.get('file_name', 'مصدر غير معروف'),
                    "metadata": doc.metadata
                })
            
            return results
            
        except Exception as e:
            logger.error(f"❌ Error searching documents: {str(e)}")
            return []
    
    def get_stats(self) -> Dict:
        """Get engine statistics"""
        return {
            "total_documents": self.get_document_count(),
            "chat_history_length": len(self.chat_history),
            "collection_name": self.vector_store.collection_name,
            "model_name": self.llm_handler.model_name,
            "available_sources": self.vector_store.get_all_sources()
        }
    
    def get_all_sources(self) -> List[str]:
        """Get list of all indexed source files"""
        return self.vector_store.get_all_sources()