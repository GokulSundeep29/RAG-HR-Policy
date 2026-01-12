import json
import time
from pathlib import Path
from typing import List, Dict
from retriever import HybridRetriever, load_config
from logger import log_all, get_logger

logger = get_logger()

@log_all
def load_eval_data(eval_file: str) -> List[Dict]:
    """Load evaluation data from JSONL file"""
    questions = []
    with open(eval_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return questions


@log_all
def calculate_metrics(predictions: List[str], expected: List[str]) -> Dict:
    """Calculate evaluation metrics"""
    # Simple metrics - in production, use more sophisticated evaluation
    # For now, we'll use basic string similarity and token-based metrics
    
    total = len(predictions)
    if total == 0:
        return {
            "total_questions": 0,
            "error": "No questions to evaluate"
        }
    
    # Calculate average response length
    avg_response_length = sum(len(pred) for pred in predictions) / total
    
    # Calculate average token count (rough estimate: 4 chars per token)
    avg_tokens = sum(len(pred) // 4 for pred in predictions) / total
    
    # Simple accuracy based on keyword overlap (basic metric)
    # In production, use semantic similarity or LLM-based evaluation
    keyword_matches = 0
    for pred, exp in zip(predictions, expected):
        pred_lower = pred.lower()
        exp_lower = exp.lower()
        # Check if key terms from expected appear in prediction
        exp_words = set(exp_lower.split())
        pred_words = set(pred_lower.split())
        if len(exp_words) > 0:
            overlap = len(exp_words & pred_words) / len(exp_words)
            if overlap > 0.3:  # At least 30% keyword overlap
                keyword_matches += 1
    
    keyword_accuracy = keyword_matches / total if total > 0 else 0
    
    return {
        "total_questions": total,
        "avg_response_length": round(avg_response_length, 2),
        "avg_tokens": round(avg_tokens, 2),
        "keyword_accuracy": round(keyword_accuracy, 4),
        "keyword_matches": keyword_matches
    }


@log_all
def run_evaluation(eval_file: str) -> Dict:
    """Run evaluation on eval.jsonl file"""
    # Load evaluation data
    eval_data = load_eval_data(eval_file)
    
    if not eval_data:
        return {
            "error": "No evaluation data found",
            "total_questions": 0
        }
    
    # Initialize retriever
    config = load_config()
    retriever = HybridRetriever(config)
    
    # Run predictions
    predictions = []
    expected = []
    timings = []
    errors = []
    
    for i, item in enumerate(eval_data):
        question = item.get("question", "")
        expected_answer = item.get("expected_answer", "")
        
        if not question:
            errors.append(f"Question {i+1}: Missing question field")
            continue
        
        try:
            start = time.time()
            result = retriever.retrieve_and_generate(question)
            elapsed = time.time() - start
            
            predictions.append(result["answer"])
            expected.append(expected_answer)
            timings.append(elapsed * 1000)  # Convert to ms
            
        except Exception as e:
            errors.append(f"Question {i+1}: {str(e)}")
            predictions.append("")
            expected.append(expected_answer)
            timings.append(0)
    
    # Calculate metrics
    metrics = calculate_metrics(predictions, expected)
    
    # Add timing statistics
    if timings:
        metrics["timings_ms"] = {
            "avg": round(sum(timings) / len(timings), 2),
            "min": round(min(timings), 2),
            "max": round(max(timings), 2),
            "total": round(sum(timings), 2)
        }
    
    # Add error information
    if errors:
        metrics["errors"] = errors
        metrics["error_count"] = len(errors)
    
    return metrics


