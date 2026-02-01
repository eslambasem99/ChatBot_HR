"""
Document processing module for OFFLINE indexing
"""
from typing import List, Dict
from pathlib import Path
from docx import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document as LangchainDocument
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DocumentProcessor:
    """Handles document loading and processing for offline indexing"""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize document processor
        
        Args:
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""]
        )
    
    def load_docx(self, file_path: Path) -> str:
        """
        Load content from Word document
        
        Args:
            file_path: Path to the Word document
            
        Returns:
            Extracted text content
        """
        try:
            doc = Document(file_path)
            full_text = []
            
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    full_text.append(paragraph.text)
            
            # Process tables
            for table in doc.tables:
                for row in table.rows:
                    row_text = [cell.text for cell in row.cells]
                    full_text.append(" | ".join(row_text))
            
            content = "\n".join(full_text)
            logger.info(f"Successfully loaded document: {file_path.name}")
            return content
            
        except Exception as e:
            logger.error(f"Error loading document {file_path}: {str(e)}")
            raise
    
    def split_text(self, text: str, metadata: dict = None) -> List[LangchainDocument]:
        """
        Split text into chunks
        
        Args:
            text: Text to split
            metadata: Optional metadata for chunks
            
        Returns:
            List of document chunks
        """
        try:
            chunks = self.text_splitter.create_documents(
                texts=[text],
                metadatas=[metadata or {}]
            )
            logger.info(f"Split text into {len(chunks)} chunks")
            return chunks
            
        except Exception as e:
            logger.error(f"Error splitting text: {str(e)}")
            raise
    
    def process_directory(self, data_dir: Path) -> List[LangchainDocument]:
        """
        Process all .docx files in a directory (OFFLINE INDEXING)
        
        Args:
            data_dir: Directory containing .docx files
            
        Returns:
            List of all document chunks ready for vector store
        """
        all_chunks = []
        docx_files = list(data_dir.glob("*.docx"))
        
        if not docx_files:
            logger.warning(f"No .docx files found in {data_dir}")
            return all_chunks
        
        logger.info(f"Found {len(docx_files)} documents to process")
        
        for docx_file in docx_files:
            try:
                # Load document
                content = self.load_docx(docx_file)
                
                if not content or len(content.strip()) == 0:
                    logger.warning(f"Empty content in {docx_file.name}, skipping")
                    continue
                
                # Metadata
                metadata = {
                    "source": str(docx_file),
                    "file_name": docx_file.name,
                    "file_size": docx_file.stat().st_size
                }
                
                # Split into chunks
                chunks = self.split_text(content, metadata)
                all_chunks.extend(chunks)
                
                logger.info(f"✅ Processed {docx_file.name}: {len(chunks)} chunks")
                
            except Exception as e:
                logger.error(f"❌ Failed to process {docx_file.name}: {str(e)}")
                continue
        
        logger.info(f"✅ Total chunks created: {len(all_chunks)}")
        return all_chunks   