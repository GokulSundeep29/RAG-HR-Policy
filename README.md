# RAG System Documentation

## 1. System Overview

This is a Retrieval-Augmented Generation (RAG) system built with FastAPI that enables document ingestion and question answering. The system consists of four main components:

- **Ingestion**: Upload, parse, chunk, and embed documents
- **Retrieval**: Hybrid search combining semantic and keyword-based retrieval
- **Reranking**: Cross-encoder reranking to improve relevance
- **Generation**: LLM-based answer generation with citations

## 2. Retrieval Strategy

### Hybrid Retrieval

The system uses **Hybrid Retrieval** that combines:

- **Dense (Semantic) Search**: FAISS similarity search with OpenAI embeddings
- **Sparse (Keyword) Search**: Maximal Marginal Relevance (MMR) as a proxy for keyword-based search

The hybrid approach uses a weighted combination controlled by `hybrid_alpha`:

- `hybrid_alpha: 0.5` (configurable in `src/config.yml`)
- `0` = dense only (semantic search)
- `1` = sparse only (keyword search)
- `0.5` = balanced combination

### Parameters

- **k**: 10 (initial retrieval count)
- **rerank_k**: 5 (documents after reranking)
- **hybrid_alpha**: 0.5 (weight for hybrid search)

All parameters are configurable in `src/config.yml`.

## 3. Models Used

- **Embedding Model**: `text-embedding-3-small` (OpenAI)
- **LLM**: `gpt-4o-mini` (OpenAI)
- **Reranker**: `cross-encoder/ms-marco-MiniLM-L-6-v2` (Sentence Transformers)
- **Vector Store**: FAISS (local, in-memory)

## 4. Approach

### 4.1 Document Loading

#### PDF Parsing

- **Tool**: `UnstructuredLoader` with `hi_res` strategy
- **Mode**: `elements` (preserves document structure)
- **Features**:
  - Table structure inference: enabled
  - API-based partitioning: enabled

#### Chunking Strategy

**Section-aware semantic chunking** - Not using `RecursiveCharacterTextSplitter` as it is unable to capture table data.

- Groups content by sections/headers
- Tables are converted to natural language
- Preserves document structure and policy boundaries
- Each chunk maintains section context

### 4.2 Retrieval Pipeline

1. **Hybrid Retrieve**: Get top k=10 documents
   - Dense: semantic similarity search using FAISS
   - Sparse: MMR for diversity and keyword matching
   - Combine with weighted average (alpha=0.5)

2. **Rerank**: Reduce to top rerank_k=5 documents
   - Cross-encoder reranking for better relevance
   - Scores normalized to 0-1 range

3. **Generate**: Create answer from reranked context
   - No compression step
   - Direct context building from reranked documents

### 4.3 Generation

- **Prompt**: System + context + question
- **Answer Cleaning**: Removes citation markers from response
- **Citations**: Returned separately with normalized scores (0-1)
- **Memory**: Not adding memory, because all the data is factual and user query is answered independently from the ingested documents without conversation history to keep responses accurate

## 5. Loading Process

```
PDF upload → Parse → Chunk → Embed → Store in FAISS
```

- Chunks saved as text files in `data/chunks/`
- Vector store persisted in `data/vector_db/`

## 6. Generation Process

```
Query → Hybrid Retrieve (k=10) → Rerank (k=5) → Build Context → Generate Answer
```

**Response includes:**
- `answer`: Generated answer text
- `citations`: Array of citation objects with IDs and scores
- `usage`: Token usage statistics (prompt_tokens, completion_tokens)
- `timings_ms`: Timing breakdown (retrieve, rerank, generate)

## 7. Evaluation

- **Endpoint**: `/eval`
- **Requires**: `eval/eval.jsonl` with question/answer pairs
- **Format**: Each line should be a JSON object: `{"question": "...", "expected_answer": "..."}`
- **Metrics**:
  - Keyword accuracy
  - Average response length
  - Average tokens
  - Timing statistics (avg, min, max, total)

## 8. API Endpoints

### `POST /ingest`

Upload and process a document (PDF).

**Request**: Multipart form data with file upload

**Response**:
```json
{
  "status": "success",
  "filename": "document.pdf",
  "chunks_created": 42,
  "chunks_folder": "/path/to/data/chunks",
  "chunks": [...]
}
```

### `GET /ask?q=<question>`

Ask a question and get an answer with citations.

**Response**:
```json
{
  "answer": "Generated answer text...",
  "citations": [
    {"id": "chunk_id#1", "score": 0.85},
    {"id": "chunk_id#2", "score": 0.78}
  ],
  "usage": {
    "prompt_tokens": 1234,
    "completion_tokens": 567
  },
  "timings_ms": {
    "retrieve": 45.2,
    "rerank": 12.3,
    "generate": 1234.5
  }
}
```

### `GET /eval`

Run evaluation on `eval/eval.jsonl` and return metrics.

**Response**:
```json
{
  "total_questions": 10,
  "avg_response_length": 245.5,
  "avg_tokens": 61.4,
  "keyword_accuracy": 0.8000,
  "keyword_matches": 8,
  "timings_ms": {
    "avg": 1234.5,
    "min": 890.2,
    "max": 1567.8,
    "total": 12345.0
  }
}
```

## 9. Configuration

All configuration is in `src/config.yml`:

```yaml
models:
  embedding: "text-embedding-3-small"
  llm: "gpt-4o-mini"
  reranker: "cross-encoder/ms-marco-MiniLM-L-6-v2"

retrieval:
  k: 10
  rerank_k: 5
  hybrid_alpha: 0.5

budgets:
  max_prompt_tokens: 4000
  max_completion_tokens: 1000
  max_context_tokens: 3000

vector_store:
  type: "faiss"
  path: "./data/vector_db"

chunks:
  path: "./data/chunks"

api:
  host: "0.0.0.0"
  port: 8000
  max_file_size_mb: 50
```

## 10. Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Set up environment variables:
```bash
# Create .env file
OPENAI_API_KEY=your_api_key_here
```

3. Run the API:
```bash
python src/api.py
```

Or using uvicorn directly:
```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

## 11. Project Structure

```
OspectraTest/
├── src/
│   ├── api.py              # FastAPI endpoints
│   ├── retriever.py        # RAG pipeline (retrieve, rerank, generate)
│   ├── load_to_vector.py   # Document ingestion
│   ├── prompts.py          # Prompt templates
│   ├── logger.py           # Logging utilities
│   ├── evaluate.py         # Evaluation script
│   └── config.yml          # Configuration file
├── data/
│   ├── chunks/             # Saved chunk files
│   └── vector_db/          # FAISS vector store
├── eval/
│   └── eval.jsonl          # Evaluation dataset
├── logs/                   # Application logs
└── docs/                   # Source documents
```

## 12. Notes

- The system is **stateless** - each query is answered independently
- No conversation memory is maintained to ensure factual accuracy
- All data is stored locally (FAISS, no cloud dependencies)
- Chunks are saved as text files for inspection and debugging

