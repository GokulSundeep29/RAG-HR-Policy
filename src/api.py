import os
import json
import tempfile
from pathlib import Path
from typing import Optional
import uvicorn
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from load_to_vector import load_config, process_and_store_file
from retriever import HybridRetriever
from logger import log_all, get_logger
from evaluate import run_evaluation

app = FastAPI(title="RAG API", description="Document ingestion and question answering API")
logger = get_logger()

# Global retriever instance
retriever: Optional[HybridRetriever] = None


@log_all
def get_retriever() -> HybridRetriever:
    """Get or initialize retriever"""
    global retriever
    if retriever is None:
        config = load_config()
        retriever = HybridRetriever(config)
    return retriever


@app.get("/")
@log_all
async def root():
    """Root endpoint"""
    return {"message": "RAG API is running", "endpoints": ["/ingest", "/ask", "/eval"]}


@app.post("/ingest")
@log_all
async def ingest_document(file: UploadFile = File(...)):
    """
    Upload and process a document (PDF).
    Parses, chunks, embeds, and upserts into vector store.
    """
    # Validate file type
    file_extension = Path(file.filename).suffix.lower()
    if file_extension not in [".pdf"]:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file_extension}. Supported types: .pdf"
        )
    
    # Load config
    config = load_config()
    max_size_mb = config.get("api", {}).get("max_file_size_mb", 50)
    max_size_bytes = max_size_mb * 1024 * 1024
    
    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as tmp_file:
        try:
            # Read file in chunks to handle large files
            content = await file.read()
            if len(content) > max_size_bytes:
                raise HTTPException(
                    status_code=400,
                    detail=f"File size exceeds maximum allowed size of {max_size_mb}MB"
                )
            
            tmp_file.write(content)
            tmp_file_path = tmp_file.name
            
            # Process and store
            result = process_and_store_file(tmp_file_path, file_extension, config)
            
            # Reset retriever to reload vector store
            global retriever
            retriever = None
            
            return JSONResponse(content={
                "status": "success",
                "filename": file.filename,
                "chunks_created": result["chunks_created"],
                "chunks_folder": result.get("chunks_folder"),
                "chunks": result.get("chunks", []),
                "message": f"Successfully ingested {file.filename}"
            })
        
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")
        
        finally:
            # Clean up temporary file
            if os.path.exists(tmp_file_path):
                os.unlink(tmp_file_path)


@app.get("/ask")
@log_all
async def ask_question(q: str = Query(..., description="Question to ask")):
    """
    Ask a question and get an answer with citations.
    Performs: hybrid retrieve → rerank → generate
    """
    if not q or not q.strip():
        raise HTTPException(status_code=400, detail="Query parameter 'q' is required")
    
    try:
        retriever_instance = get_retriever()
        result = retriever_instance.retrieve_and_generate(q)
        
        return JSONResponse(content=result)
    
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")


@app.get("/eval")
@log_all
async def evaluate():
    """
    Run evaluation on eval.jsonl and return metrics.
    """
    eval_file = Path(__file__).parent.parent / "eval" / "eval.jsonl"
    
    if not eval_file.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Evaluation file not found at {eval_file}. Please create eval.jsonl with format: {{'question': '...', 'expected_answer': '...'}}"
        )
    
    try:
        metrics = run_evaluation(str(eval_file))
        return JSONResponse(content=metrics)
    except ImportError:
        raise HTTPException(
            status_code=500,
            detail="evaluate.py not found. Please create the evaluation script."
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error running evaluation: {str(e)}")


if __name__ == "__main__":
    
    config = load_config()
    api_config = config.get("api", {})
    uvicorn.run(
        "api:app",
        host=api_config.get("host", "0.0.0.0"),
        port=api_config.get("port", 8000),
        reload=True
    )

