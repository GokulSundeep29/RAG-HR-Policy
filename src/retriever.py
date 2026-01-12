import os
import re
import time
import yaml
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from sentence_transformers import CrossEncoder
from dotenv import load_dotenv
from prompts import get_rag_prompt
from logger import log_all, get_logger

load_dotenv()
logger = get_logger()

@log_all
def load_config():
    """Load configuration from config.yml"""
    config_path = Path(__file__).parent / "config.yml"
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


class HybridRetriever:
    """Hybrid retrieval with reranking"""
    
    @log_all
    def __init__(self, config: dict):
        self.config = config
        self.model_config = config.get("models", {})
        self.retrieval_config = config.get("retrieval", {})
        self.budget_config = config.get("budgets", {})
        
        # Initialize embeddings
        self.embeddings = OpenAIEmbeddings(
            model=self.model_config.get("embedding", "text-embedding-3-small")
        )
        
        # Initialize LLM
        self.llm = ChatOpenAI(
            model=self.model_config.get("llm", "gpt-4o-mini"),
            temperature=0
        )
        
        # Initialize reranker
        reranker_model = self.model_config.get("reranker", "cross-encoder/ms-marco-MiniLM-L-6-v2")
        self.reranker = CrossEncoder(reranker_model)
        
        # Load vector store
        self.vector_store = self._load_vector_store()
        
    @log_all
    def _load_vector_store(self) -> FAISS:
        """Load vector store from disk"""
        vs_config = self.config.get("vector_store", {})
        persist_path = vs_config.get("path", "./data/vector_db")
        
        # Convert to absolute path if it's relative
        if not os.path.isabs(persist_path):
            project_root = Path(__file__).parent.parent
            persist_path = project_root / persist_path.lstrip("./")
        
        persist_path = str(persist_path)
        
        if not os.path.exists(persist_path) or not os.listdir(persist_path):
            raise ValueError(f"Vector store not found at {persist_path}. Please ingest documents first.")
        
        return FAISS.load_local(
            persist_path,
            self.embeddings,
            allow_dangerous_deserialization=True
        )
    
    @log_all
    def hybrid_retrieve(self, query: str, k: int) -> List[Document]:
        """Perform hybrid retrieval (dense + sparse)"""
        alpha = self.retrieval_config.get("hybrid_alpha", 0.5)
        
        # Dense retrieval (semantic search)
        dense_docs = self.vector_store.similarity_search_with_score(query, k=k)
        
        # sparse retrieval
        mmr_docs = self.vector_store.max_marginal_relevance_search(query, k=k, fetch_k=k*2)
        
        # Combine results 
        doc_scores = {}
        
        # Add dense results
        for doc, score in dense_docs:
            doc_id = doc.metadata.get("chunk_id", str(hash(doc.page_content)))
            if doc_id not in doc_scores:
                doc_scores[doc_id] = {"doc": doc, "dense_score": 1 - score, "sparse_score": 0}
            else:
                doc_scores[doc_id]["dense_score"] = 1 - score
        
        # Add sparse results (MMR)
        for i, doc in enumerate(mmr_docs):
            doc_id = doc.metadata.get("chunk_id", str(hash(doc.page_content)))
            if doc_id not in doc_scores:
                doc_scores[doc_id] = {"doc": doc, "dense_score": 0, "sparse_score": 1 - (i / len(mmr_docs))}
            else:
                doc_scores[doc_id]["sparse_score"] = 1 - (i / len(mmr_docs))
        
        # Combine scores
        combined_docs = []
        for doc_data in doc_scores.values():
            combined_score = (alpha * doc_data["dense_score"] + 
                            (1 - alpha) * doc_data["sparse_score"])
            combined_docs.append((doc_data["doc"], combined_score))
        
        # Sort by combined score and return top k
        combined_docs.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in combined_docs[:k]]
    
    @log_all
    def rerank(self, query: str, documents: List[Document], top_k: int) -> List[Tuple[Document, float]]:
        """Rerank documents using cross-encoder"""
        if not documents:
            return []
        
        # Prepare pairs for reranking
        pairs = [[query, doc.page_content] for doc in documents]
        
        # Get reranking scores
        scores = self.reranker.predict(pairs)
        
        # Normalize scores to 0-1 range 
        if len(scores) > 0:
            min_score = float(min(scores))
            max_score = float(max(scores))
            
            # If all scores are the same, set them to 0.5
            if max_score == min_score:
                normalized_scores = [0.5] * len(scores)
            else:
                
                normalized_scores = [
                    float((score - min_score) / (max_score - min_score))
                    for score in scores
                ]
        else:
            normalized_scores = []
        
        # Combine documents with normalized scores
        doc_scores = list(zip(documents, normalized_scores))
        
        # Sort by score (descending)
        doc_scores.sort(key=lambda x: x[1], reverse=True)
        
        # Return top k
        return doc_scores[:top_k]
    
    @log_all
    def generate_answer(self, query: str, context: str) -> Dict:
        """Generate answer using LLM"""
        prompt_template = get_rag_prompt()
        
        chain = prompt_template | self.llm | StrOutputParser()
        
        response = chain.invoke({"query": query, "context": context})
        
        # Remove citation markers from answer 
        response = re.sub(r'\[[^\]]*#\d+\]', '', response)
        # Clean up any extra whitespace
        response = re.sub(r'\s+', ' ', response).strip()
        # Fix any double spaces or newlines
        response = re.sub(r'\n\s*\n', '\n\n', response)
        
        # Extract usage info (approximate)
        prompt_tokens = len((prompt_template.format_messages(
            query=query, context=context
        )[0].content + prompt_template.format_messages(
            query=query, context=context
        )[1].content)) // 4
        
        completion_tokens = len(response) // 4
        
        return {
            "answer": response,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens
            }
        }
    
    @log_all
    def retrieve_and_generate(self, query: str) -> Dict:
        """Complete pipeline: retrieve → rerank → generate"""
        timings = {}
        
        # Retrieve
        start = time.time()
        k = self.retrieval_config.get("k", 10)
        retrieved_docs = self.hybrid_retrieve(query, k)
        timings["retrieve"] = (time.time() - start) * 1000
        
        # Rerank
        start = time.time()
        rerank_k = self.retrieval_config.get("rerank_k", 5)
        reranked_docs = self.rerank(query, retrieved_docs, rerank_k)
        timings["rerank"] = (time.time() - start) * 1000
        
        # Extract documents and scores
        documents = [doc for doc, _ in reranked_docs]
        
        # Build context from documents
        context = "\n\n".join([
            f"[{doc.metadata.get('chunk_id', 'unknown')}]\n{doc.page_content}"
            for doc in documents
        ])
        
        # Generate
        start = time.time()
        result = self.generate_answer(query, context)
        timings["generate"] = (time.time() - start) * 1000
        
        # Extract citations with normalized scores (0-1 range)
        citations = [
            {"id": doc.metadata.get("chunk_id", "unknown"), "score": round(float(score), 2)}
            for doc, score in reranked_docs
        ]
        
        return {
            "answer": result["answer"],
            "citations": citations,
            "usage": result["usage"],
            "timings_ms": timings
        }
