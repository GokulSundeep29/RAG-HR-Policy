import os
import sys
import json
import yaml
from pathlib import Path
import traceback
from typing import List, Optional
from collections import defaultdict
from langchain_unstructured import UnstructuredLoader
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from logger import log_all, get_logger

# SET ENV VARIABLE
load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
os.environ["UNSTRUCTURED_API_KEY"] = os.getenv("UNSTRUCTURED_API_KEY")

logger = get_logger()

@log_all
def load_config():
    """Load configuration from config.yml"""
    config_path = Path(__file__).parent / "config.yml"
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

@log_all
def parse_pdf(file_path: str) -> List[Document]:
    """Parse PDF file with layout-aware parsing using UnstructuredLoader"""
    logger.info(f"Parsing PDF: {file_path}")
    try:
        loader = UnstructuredLoader(
            file_path=file_path,
            partition_via_api=True,
            mode="elements",
            infer_table_structure=True,
            strategy="hi_res",  
            ocr_languages=None 
        )
        documents = loader.load()
        logger.info(f"PDF parsing completed: {len(documents)} elements extracted")
        
        # Check for empty documents
        empty_docs = [i for i, doc in enumerate(documents) if not doc.page_content or not doc.page_content.strip()]
        if empty_docs:
            logger.warning(f"Found {len(empty_docs)} empty documents at indices: {empty_docs[:10]}")
        
        # Preview first 5 documents
        for i, doc in enumerate(documents[:5]):
            content_len = len(doc.page_content) if doc.page_content else 0
            content_preview = doc.page_content[:100] if doc.page_content else "[EMPTY]"
            logger.debug(f"PDF element {i}: {content_len} chars - Preview: {content_preview}")
        
        # Filter out empty documents before returning
        valid_documents = [doc for doc in documents if doc.page_content and doc.page_content.strip()]
        logger.info(f"Filtered to {len(valid_documents)} valid documents (removed {len(documents) - len(valid_documents)} empty)")
        
        # If no valid documents, try combining all elements into one document
        if not valid_documents and documents:
            logger.warning("No valid documents found, attempting to combine all elements")
            combined_text = "\n\n".join([
                doc.page_content for doc in documents 
                if doc.page_content
            ])
            if combined_text.strip():
                
                combined_doc = Document(
                    page_content=combined_text.strip(),
                    metadata={"source": file_path, "type": "pdf"}
                )
                valid_documents = [combined_doc]
                logger.info(f"Created combined document with {len(combined_text)} characters")
        
        # Add metadata
        for doc in valid_documents:
            if "source" not in doc.metadata:
                doc.metadata["source"] = file_path
            if "type" not in doc.metadata:
                doc.metadata["type"] = "pdf"
        
        if not valid_documents:
            logger.error(f"No valid content extracted from PDF: {file_path}")
            raise ValueError(f"Failed to extract any text content from PDF: {file_path}")
        
        return valid_documents
    except Exception as e:
        logger.error(f"Error parsing PDF {file_path}: {str(e)}", exc_info=True)
        raise

@log_all
def load_document(file_path: str, file_extension: str) -> List[Document]:
    """Load document based on file extension"""
    ## Currently only supporting PDF files
    file_extension = file_extension.lower()
    
    if file_extension == ".pdf":
        return parse_pdf(file_path)

    else:
        raise ValueError(f"Unsupported file type: {file_extension}")

@log_all
def semantize_table(table_text: str, section: str) -> str:
    """
    Convert a raw table text into semantic natural language sentences.
    """
    lines = [l.strip() for l in table_text.split("\n") if l.strip()]
    if len(lines) < 2:
        return table_text  # fallback

    header = lines[0].split()
    rows = lines[1:]

    sentences = [f"Table under section '{section}':"]

    for row in rows:
        values = row.split()
        if len(values) != len(header):
            sentences.append(row)
            continue

        facts = []
        for h, v in zip(header, values):
            facts.append(f"{h} is {v}")

        sentence = "For this entry, " + ", ".join(facts) + "."
        sentences.append(sentence)

    return "\n".join(sentences)

@log_all
def chunk_docs(documents: List[Document], config: dict) -> List[Document]:
    """
    Section-aware + table-aware + semantic-table chunking.
    Tables are converted into natural language text.
    """
    chunks = []
    text_buffer = []
    table_buffer = []
    current_section = "General"
    in_table = False

    def flush_text():
        nonlocal text_buffer
        if text_buffer:
            chunks.append(
                Document(
                    page_content="\n\n".join(text_buffer),
                    metadata={
                        "section": current_section,
                        "type": "section",
                        "source": documents[0].metadata.get("source")
                    }
                )
            )
            text_buffer = []

    def flush_table():
        nonlocal table_buffer
        if table_buffer:
            raw_table = "\n".join(table_buffer)
            semantic_table = semantize_table(raw_table, current_section)

            chunks.append(
                Document(
                    page_content=semantic_table,
                    metadata={
                        "section": current_section,
                        "type": "table_semantic",
                        "source": documents[0].metadata.get("source")
                    }
                )
            )
            table_buffer = []

    for doc in documents:
        text = doc.page_content.strip()
        element_type = doc.metadata.get("type", "").lower()

        if not text:
            continue

        # Section detection
        if element_type in {"title", "header"} or text[:2].replace(".", "").isdigit():
            flush_text()
            flush_table()
            current_section = text
            text_buffer.append(text)
            in_table = False
            continue

        # Table rows
        if element_type == "table":
            in_table = True
            table_buffer.append(text)
            continue

        # Leaving table
        if in_table:
            flush_table()
            in_table = False

        text_buffer.append(text)

    flush_text()
    flush_table()

    logger.info(f"Created {len(chunks)} semantic chunks (tables semantized)")
    return chunks


@log_all
def save_chunks_to_folder(chunked_docs: List[Document], config: dict) -> str:
    """Save chunks to separate folder as text files"""
    chunks_config = config.get("chunks", {})
    chunks_path = chunks_config.get("path", "./data/chunks")
    
    # Resolve path relative to project root
    if not os.path.isabs(chunks_path):
        project_root = Path(__file__).parent.parent
        chunks_path = project_root / chunks_path.lstrip("./")
    
    # Create chunks directory
    chunks_dir = Path(chunks_path)
    chunks_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Chunks will be saved to: {chunks_dir}")
    
    # Save each chunk as a text file
    chunk_files = []
    saved_count = 0
    for doc in chunked_docs:
        # Skip empty chunks
        if not doc.page_content or not doc.page_content.strip():
            logger.warning(f"Skipping empty chunk with ID: {doc.metadata.get('chunk_id', 'unknown')}")
            continue
        
        chunk_id = doc.metadata.get("chunk_id", f"chunk_{saved_count}")
        
        # Create filename from chunk_id 
        filename = chunk_id.replace("#", "_") + ".txt"
        file_path = chunks_dir / filename
        
        # Write chunk content to text file
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                # Write header information
                f.write(f"Chunk ID: {chunk_id}\n")
                f.write(f"Source: {doc.metadata.get('source', 'unknown')}\n")
                f.write(f"Type: {doc.metadata.get('type', 'unknown')}\n")
                f.write(f"Text Length: {len(doc.page_content)} characters\n")
                f.write("-" * 80 + "\n\n")
                f.write(doc.page_content)
            
            chunk_files.append({
                "chunk_id": chunk_id,
                "filename": filename,
                "path": str(file_path),
                "text_length": len(doc.page_content)
            })
            saved_count += 1
            logger.debug(f"Saved chunk {chunk_id} ({len(doc.page_content)} chars) to {file_path}")
        except Exception as e:
            logger.error(f"Error saving chunk {chunk_id} to {file_path}: {str(e)}")
            continue
    
    # Create an index JSON file with all chunk metadata
    index_file = chunks_dir / "chunks_index.json"
    index_data = {
        "total_chunks": len(chunked_docs),
        "chunks": [
            {
                "chunk_id": doc.metadata.get("chunk_id"),
                "source": doc.metadata.get("source"),
                "type": doc.metadata.get("type"),
                "text_length": len(doc.page_content),
                "filename": doc.metadata.get("chunk_id", "unknown").replace("#", "_") + ".txt"
            }
            for doc in chunked_docs
        ]
    }
    
    with open(index_file, 'w', encoding='utf-8') as f:
        json.dump(index_data, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Saved {saved_count} chunks as text files to {chunks_dir}")
    if saved_count == 0:
        logger.warning("No chunks were saved - all chunks may be empty")
    return str(chunks_dir)

@log_all
def create_vector_store(documents: List[Document], config: dict, persist_path: Optional[str] = None):
    """Create or update vector store with documents"""
    vs_config = config.get("vector_store", {})
    model_config = config.get("models", {})
    
    embeddings = OpenAIEmbeddings(model=model_config.get("embedding", "text-embedding-3-small"))
    
    persist_path = persist_path or vs_config.get("path", "./data/vector_db")
    
    # Convert to absolute path if it's relative
    if not os.path.isabs(persist_path):
        project_root = Path(__file__).parent.parent
        persist_path = project_root / persist_path.lstrip("./")
    
    persist_path = str(persist_path)
    Path(persist_path).mkdir(parents=True, exist_ok=True)
    logger.info(f"Vector store path: {persist_path}")
    
    # Check if vector store already exists
    if os.path.exists(persist_path) and os.listdir(persist_path):
        # Load existing vector store
        vector_store = FAISS.load_local(
            persist_path,
            embeddings,
            allow_dangerous_deserialization=True
        )
        if documents:
            # Filter out any empty documents before adding
            valid_docs = [doc for doc in documents if doc.page_content and doc.page_content.strip()]
            if valid_docs:
                vector_store.add_documents(valid_docs)
            else:
                logger.warning("No valid documents to add to existing vector store")
        else:
            logger.warning("No documents provided to add to existing vector store")
    else:
        if not documents:
            raise ValueError("No documents provided to create vector store")
        
        # Filter out any empty documents
        valid_docs = [doc for doc in documents if doc.page_content and doc.page_content.strip()]
        if not valid_docs:
            raise ValueError("No valid (non-empty) documents to create vector store")
        
        vector_store = FAISS.from_documents(
            documents=valid_docs,
            embedding=embeddings
        )
    
    # Save vector store
    vector_store.save_local(persist_path)
    return vector_store


@log_all
def process_and_store_file(file_path: str, file_extension: str, config: dict) -> dict:
    """Process file and store in vector database"""
    # Load document
    documents = load_document(file_path, file_extension)
    logger.info(f"Loaded {len(documents)} document(s) from {file_path}")
    
    # Log document content preview
    for i, doc in enumerate(documents[:3]):  # Show first 3 documents
        content_preview = doc.page_content[:200] if doc.page_content else "[EMPTY]"
        logger.debug(f"Document {i}: {len(doc.page_content) if doc.page_content else 0} chars - Preview: {content_preview}")
    
    # Chunk documents
    chunked_docs = chunk_docs(documents, config)
    logger.info(f"Created {len(chunked_docs)} chunks from {len(documents)} document(s)")
   
    # Filter out empty documents and add chunk IDs to metadata
    valid_chunks = []
    empty_count = 0
    for i, doc in enumerate(chunked_docs):
        if not doc.page_content or not doc.page_content.strip():
            empty_count += 1
            logger.warning(f"Skipping empty chunk {i} (content length: {len(doc.page_content) if doc.page_content else 0})")
            continue
        
        source_name = Path(doc.metadata.get("source", "unknown")).stem
        doc.metadata["chunk_id"] = f"{source_name}#{i}"
        valid_chunks.append(doc)
    
    logger.info(f"Filtered out {empty_count} empty chunks, {len(valid_chunks)} valid chunks remaining")
    chunked_docs = valid_chunks
    
    # Save chunks to separate folder
    chunks_folder = save_chunks_to_folder(chunked_docs, config)
    
    # Create/update vector store
    vector_store = create_vector_store(chunked_docs, config)
    
    return {
        "status": "success",
        "chunks_created": len(chunked_docs),
        "vector_store_path": config.get("vector_store", {}).get("path", "./vector_db"),
        "chunks_folder": chunks_folder
    }


if __name__ == "__main__":

    pdf_filename = "HR_Policies_2025.pdf"
    docs_folder = Path(__file__).parent.parent / "docs"
    pdf_path = docs_folder / pdf_filename
    
    if not pdf_path.exists():
        logger.error(f"PDF file not found at {pdf_path}")
        print(f"Error: PDF file not found at {pdf_path}")
        sys.exit(1)
    
    logger.info(f"Loading PDF: {pdf_path}")
    print(f"Loading PDF: {pdf_path}")
    
    # Load config
    config = load_config()
    
    try:
        # Process and store the PDF
        result = process_and_store_file(str(pdf_path), ".pdf", config)
        
        logger.info(f"Successfully loaded PDF: {result['chunks_created']} chunks created")
        print(f"Successfully loaded PDF!")
        print(f"Chunks created: {result['chunks_created']}")
        print(f"Vector store path: {result['vector_store_path']}")
        print(f"You can now query the document using: /ask?q=your_question")
        
    except Exception as e:
        logger.error(f"Error loading PDF: {str(e)}", exc_info=True)
        print(f"Error loading PDF: {str(e)}")
        traceback.print_exc()
        sys.exit(1)