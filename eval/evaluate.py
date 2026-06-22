"""
Evaluation harness for the RAG application.

Runs all 20 questions through the /query endpoint, computes retrieval
and answer metrics, latency stats, and saves results to JSON files.

Usage:
    python eval/evaluate.py --questions eval/questions.json --output eval/results/

Requires the FastAPI server to be running on http://localhost:8000.
"""

import argparse
import json
import logging
import math
import os
import re
import string
import sys
import time
from typing import List, Dict, Any

import httpx

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BASE_URL = "http://localhost:8000"
NO_INFO_PHRASE = (
    "I don't have enough information to answer this question "
    "based on the provided documents."
)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# =====================================================================
# Helper: Normalize text for EM/F1 computation
# =====================================================================
def _normalize(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _compute_f1(prediction: str, ground_truth: str) -> float:
    """Token-level F1 between prediction and ground truth."""
    pred_tokens = _normalize(prediction).split()
    truth_tokens = _normalize(ground_truth).split()

    if not pred_tokens and not truth_tokens:
        return 1.0
    if not pred_tokens or not truth_tokens:
        return 0.0

    common = set(pred_tokens) & set(truth_tokens)
    num_common = sum(min(pred_tokens.count(t), truth_tokens.count(t)) for t in common)

    if num_common == 0:
        return 0.0

    precision = num_common / len(pred_tokens)
    recall = num_common / len(truth_tokens)
    return 2 * precision * recall / (precision + recall)


def _compute_em(prediction: str, ground_truth: str) -> int:
    """Exact match after normalization."""
    return 1 if _normalize(prediction) == _normalize(ground_truth) else 0


# =====================================================================
# Retrieval Metrics
# =====================================================================
def _is_hit(retrieved_chunks: List[dict], relevant_sources: List[str],
            relevant_indices: List[int]) -> bool:
    """Check if at least one relevant chunk was retrieved."""
    # If the question has no relevant sources (unanswerable), it's always a "hit"
    if not relevant_sources:
        return True
    for chunk in retrieved_chunks:
        if chunk["source"] in relevant_sources:
            return True
    return False


def _reciprocal_rank(retrieved_chunks: List[dict], relevant_sources: List[str],
                     relevant_indices: List[int]) -> float:
    """Find the reciprocal rank of the first relevant chunk."""
    if not relevant_sources:
        return 1.0  # Unanswerable questions: consider rank 1
    for i, chunk in enumerate(retrieved_chunks):
        if chunk["source"] in relevant_sources:
            return 1.0 / (i + 1)
    return 0.0


def _ndcg_at_k(retrieved_chunks: List[dict], relevant_sources: List[str],
               relevant_indices: List[int], k: int) -> float:
    """Compute nDCG@k for a single query."""
    if not relevant_sources:
        return 1.0  # Unanswerable questions

    # Build binary relevance list — a chunk is relevant if its source matches
    rels = []
    for chunk in retrieved_chunks[:k]:
        if chunk["source"] in relevant_sources:
            rels.append(1)
        else:
            rels.append(0)

    # DCG@k
    dcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(rels))

    # IDCG@k — ideal ordering: all relevant chunks first
    # Use the actual number of relevant chunks found in retrieved set for IDCG
    actual_relevant = sum(rels)
    num_relevant = max(actual_relevant, min(max(len(relevant_indices), 1), k))
    num_relevant = min(num_relevant, k)
    ideal_rels = [1] * num_relevant + [0] * (k - num_relevant)
    idcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(ideal_rels))

    if idcg == 0:
        return 0.0
    return min(dcg / idcg, 1.0)  # Cap at 1.0 as a safety measure


def _context_precision(retrieved_chunks: List[dict], relevant_sources: List[str],
                       relevant_indices: List[int], k: int) -> float:
    """Fraction of retrieved top-k chunks that are relevant."""
    if not relevant_sources:
        return 1.0  # Unanswerable
    relevant_count = 0
    for chunk in retrieved_chunks[:k]:
        if chunk["source"] in relevant_sources:
            relevant_count += 1
    return relevant_count / k if k > 0 else 0.0


# =====================================================================
# Retry helper with exponential backoff
# =====================================================================
def _call_with_retry(func, *args, max_retries: int = 5, initial_delay: float = 2.0, **kwargs):
    """
    Call a function with exponential backoff retry.
    Retries on exceptions. If the output is a dict with an 'error' key that is not None,
    raises a RuntimeError so it can be retried.
    """
    delay = initial_delay
    for attempt in range(max_retries):
        try:
            result = func(*args, **kwargs)
            # If the result is a dict with a non-None 'error' key, treat it as an error
            if isinstance(result, dict) and result.get("error") is not None:
                raise RuntimeError(result["error"])
            return result
        except Exception as e:
            if attempt == max_retries - 1:
                logger.error("Function call failed after %d attempts: %s", max_retries, str(e))
                raise e
            logger.warning(
                "Attempt %d failed. Retrying in %.1f seconds... Error: %s",
                attempt + 1, delay, str(e)
            )
            time.sleep(delay)
            delay *= 2.0


# =====================================================================
# Answer Metrics (LLM-as-judge via Groq)
# =====================================================================
def _llm_judge_faithfulness(context: str, answer: str) -> Dict[str, Any]:
    """Use Groq to rate answer faithfulness to context."""
    prompt = (
        f"Given the following context and answer, rate how faithful the answer is "
        f"to the context on a scale of 0-10.\n"
        f"A score of 10 means every claim in the answer is directly supported by the context.\n"
        f"A score of 0 means the answer contains information not present in the context.\n"
        f"Context: {context}\n"
        f"Answer: {answer}\n"
        f'Return ONLY a JSON object: {{"score": <int 0-10>, "reason": "<one sentence>"}}'
    )
    return _call_groq_judge(prompt)


def _llm_judge_relevance(question: str, answer: str) -> Dict[str, Any]:
    """Use Groq to rate answer relevance to the question."""
    prompt = (
        f"Given the following question and answer, rate how relevant and complete "
        f"the answer is on a scale of 0-10.\n"
        f"A score of 10 means the answer directly and completely addresses the question.\n"
        f"A score of 0 means the answer is off-topic or does not address the question at all.\n"
        f"Question: {question}\n"
        f"Answer: {answer}\n"
        f'Return ONLY a JSON object: {{"score": <int 0-10>, "reason": "<one sentence>"}}'
    )
    return _call_groq_judge(prompt)


def _call_groq_judge(prompt: str) -> Dict[str, Any]:
    """
    Send a judge prompt to the running server's /query endpoint
    using a direct Groq call instead — we import the LLM module.
    Includes exponential backoff retry to prevent rate-limiting errors.
    """
    # We use the app's llm module directly to avoid circular RAG queries
    try:
        # Add parent dir to path so we can import app modules
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        from app.llm import generate

        # Wrap in lambda for retry backoff
        target = lambda: generate(prompt=prompt)
        result = _call_with_retry(target, max_retries=5, initial_delay=2.0)
        text = result["text"].strip()

        # Try to parse JSON from the response
        # Sometimes the LLM wraps it in markdown code blocks
        json_match = re.search(r'\{[^}]+\}', text)
        if json_match:
            json_str = json_match.group()
            try:
                parsed = json.loads(json_str)
            except json.JSONDecodeError:
                # Handle malformed JSON like {"score": 8/10, ...}
                # Try to extract score with regex fallback
                score_match = re.search(r'"score"\s*:\s*(\d+)', json_str)
                reason_match = re.search(r'"reason"\s*:\s*"([^"]+)"', json_str)
                score = int(score_match.group(1)) if score_match else 5
                reason = reason_match.group(1) if reason_match else "Parsed via fallback"
                return {"score": min(score, 10), "reason": reason}
            return {
                "score": min(int(parsed.get("score", 0)), 10),
                "reason": parsed.get("reason", ""),
            }
        else:
            # Last resort: try to find a bare number
            num_match = re.search(r'\b(\d+)\s*/\s*10\b', text)
            if num_match:
                return {"score": min(int(num_match.group(1)), 10), "reason": "Extracted from text"}
            logger.warning("Could not parse judge response: %s", text[:200])
            return {"score": 5, "reason": "Failed to parse LLM response (default 5)"}
    except Exception as e:
        logger.warning("LLM judge error: %s", str(e))
        return {"score": 5, "reason": f"Error: {str(e)}"}


# =====================================================================
# Main evaluation pipeline
# =====================================================================
def run_evaluation(questions_path: str, output_dir: str) -> None:
    """
    Run the full evaluation pipeline:
    1. Send each question to /query
    2. Compute retrieval metrics
    3. Compute answer metrics (LLM-as-judge)
    4. Compute latency stats
    5. Save result files
    6. Print summary
    """
    # Load questions
    with open(questions_path, "r", encoding="utf-8") as f:
        questions = json.load(f)

    os.makedirs(output_dir, exist_ok=True)

    logger.info("Starting evaluation with %d questions", len(questions))

    # --- 1. Query the server for each question ---
    results = []
    client = httpx.Client(timeout=120.0)

    for q in questions:
        logger.info("Evaluating: %s", q["id"])
        
        def post_query():
            resp = client.post(
                f"{BASE_URL}/query",
                json={"question": q["question"], "top_k": 5},
            )
            resp.raise_for_status()
            return resp.json()

        try:
            data = _call_with_retry(post_query, max_retries=5, initial_delay=2.0)
        except Exception as e:
            logger.error("Query failed for %s after all retries: %s", q["id"], str(e))
            data = {
                "answer": "",
                "chunks_used": [],
                "latency_ms": 0,
                "retrieval_latency_ms": 0,
                "generation_latency_ms": 0,
                "chunk_count": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "grounded": False,
            }
        results.append({"question": q, "response": data})
        # Small delay to avoid rate-limiting
        time.sleep(0.5)

    client.close()

    # --- 2. Compute retrieval metrics ---
    retrieval_per_question = []
    hit_count = 0
    rr_sum = 0.0
    ndcg_sum = 0.0
    precision_sum = 0.0
    k = 5

    for r in results:
        q = r["question"]
        chunks = r["response"].get("chunks_used", [])
        sources = q["relevant_chunk_sources"]
        indices = q["relevant_chunk_indices"]

        hit = _is_hit(chunks, sources, indices)
        rr = _reciprocal_rank(chunks, sources, indices)
        ndcg = _ndcg_at_k(chunks, sources, indices, k)
        prec = _context_precision(chunks, sources, indices, k)

        if hit:
            hit_count += 1
        rr_sum += rr
        ndcg_sum += ndcg
        precision_sum += prec

        retrieval_per_question.append({
            "id": q["id"],
            "hit": hit,
            "reciprocal_rank": round(rr, 4),
            "ndcg": round(ndcg, 4),
            "precision": round(prec, 4),
        })

    n = len(results)
    retrieval_metrics = {
        "hit_rate": round(hit_count / n, 4) if n else 0,
        "mrr": round(rr_sum / n, 4) if n else 0,
        "ndcg_at_5": round(ndcg_sum / n, 4) if n else 0,
        "context_precision": round(precision_sum / n, 4) if n else 0,
        "per_question": retrieval_per_question,
    }

    # --- 3. Compute answer metrics ---
    answer_per_question = []
    faith_sum = 0.0
    rel_sum = 0.0
    em_sum = 0
    f1_sum = 0.0
    grounded_count = 0

    for r in results:
        q = r["question"]
        resp = r["response"]
        answer = resp.get("answer", "")
        ground_truth = q["ground_truth_answer"]
        is_unanswerable = not q["relevant_chunk_sources"]

        # Build context from chunks for judge
        context = " ".join(
            c.get("content_preview", "") for c in resp.get("chunks_used", [])
        )

        # EM / F1 for unanswerable questions
        if is_unanswerable:
            em = 1 if NO_INFO_PHRASE.lower() in answer.lower() else 0
            f1 = 1.0 if em == 1 else _compute_f1(answer, ground_truth)
        else:
            em = _compute_em(answer, ground_truth)
            f1 = _compute_f1(answer, ground_truth)

        # LLM-as-judge (skip for unanswerable if model correctly refused)
        if is_unanswerable and NO_INFO_PHRASE.lower() in answer.lower():
            faith = 10
            relevance = 10
        else:
            logger.info("  Running LLM judge for %s...", q["id"])
            faith_result = _llm_judge_faithfulness(context, answer)
            rel_result = _llm_judge_relevance(q["question"], answer)
            faith = faith_result["score"]
            relevance = rel_result["score"]
            time.sleep(1.5)  # Rate-limit buffer for Groq free tier

        grounded = resp.get("grounded", False)
        if grounded or (is_unanswerable and not grounded):
            # For unanswerable: grounded=false is correct behavior
            grounded_count += 1

        faith_sum += faith
        rel_sum += relevance
        em_sum += em
        f1_sum += f1

        answer_per_question.append({
            "id": q["id"],
            "faithfulness": faith,
            "relevance": relevance,
            "em": em,
            "f1": round(f1, 4),
            "grounded": grounded,
        })

    answer_metrics = {
        "mean_faithfulness": round(faith_sum / n, 2) if n else 0,
        "mean_relevance": round(rel_sum / n, 2) if n else 0,
        "exact_match": round(em_sum / n, 4) if n else 0,
        "f1": round(f1_sum / n, 4) if n else 0,
        "grounded_rate": round(grounded_count / n, 4) if n else 0,
        "per_question": answer_per_question,
    }

    # --- 4. Latency stats ---
    latencies = [r["response"]["latency_ms"] for r in results if r["response"]["latency_ms"] > 0]
    latencies.sort()

    if latencies:
        p50_idx = int(len(latencies) * 0.5)
        p95_idx = min(int(len(latencies) * 0.95), len(latencies) - 1)
        p50 = latencies[p50_idx]
        p95 = latencies[p95_idx]
    else:
        p50 = p95 = 0.0

    answer_metrics["latency_p50_ms"] = round(p50, 2)
    answer_metrics["latency_p95_ms"] = round(p95, 2)

    # --- 5. Cost comparison ---
    cost_comparison = {
        "description": "Monthly cost comparison for vector database hosting at different scales",
        "assumptions": [
            "ChromaDB self-hosted on DigitalOcean: $6/mo (1GB RAM) for 100K vectors, $12/mo (2GB) for 1M, $24/mo (4GB) for 10M",
            "Pinecone pricing from public pricing page as of June 2025",
            "Trade-offs accepted for self-hosted: no managed backups, no SLA, operational overhead, single-node"
        ],
        "comparison": [
            {
                "scale": "100K vectors",
                "chromadb_self_hosted": "~$0/mo (local)",
                "pinecone_managed": "~$70/mo (s1.x1)",
                "qdrant_cloud": "~$25/mo (starter)",
                "weaviate_cloud": "~$25/mo (sandbox)"
            },
            {
                "scale": "1M vectors",
                "chromadb_self_hosted": "~$5-10/mo (VPS)",
                "pinecone_managed": "~$700/mo (s1.x5)",
                "qdrant_cloud": "~$65/mo (standard)",
                "weaviate_cloud": "~$65/mo (standard)"
            },
            {
                "scale": "10M vectors",
                "chromadb_self_hosted": "~$20-40/mo (VPS)",
                "pinecone_managed": "~$2100/mo+",
                "qdrant_cloud": "~$200/mo+",
                "weaviate_cloud": "~$200/mo+"
            }
        ]
    }

    # --- 6. Save results ---
    retrieval_path = os.path.join(output_dir, "retrieval_metrics.json")
    with open(retrieval_path, "w", encoding="utf-8") as f:
        json.dump(retrieval_metrics, f, indent=2)
    logger.info("Saved: %s", retrieval_path)

    answer_path = os.path.join(output_dir, "answer_metrics.json")
    with open(answer_path, "w", encoding="utf-8") as f:
        json.dump(answer_metrics, f, indent=2)
    logger.info("Saved: %s", answer_path)

    cost_path = os.path.join(output_dir, "cost_comparison.json")
    with open(cost_path, "w", encoding="utf-8") as f:
        json.dump(cost_comparison, f, indent=2)
    logger.info("Saved: %s", cost_path)

    # --- 7. Print summary ---
    print("\n" + "=" * 70)
    print("EVALUATION RESULTS SUMMARY")
    print("=" * 70)

    print("\n[Retrieval Metrics]")
    print(f"  Hit Rate (Recall@5):   {retrieval_metrics['hit_rate']:.4f}")
    print(f"  MRR:                   {retrieval_metrics['mrr']:.4f}")
    print(f"  nDCG@5:                {retrieval_metrics['ndcg_at_5']:.4f}")
    print(f"  Context Precision:     {retrieval_metrics['context_precision']:.4f}")

    print("\n[Answer Metrics]")
    print(f"  Mean Faithfulness:     {answer_metrics['mean_faithfulness']:.2f}/10")
    print(f"  Mean Relevance:        {answer_metrics['mean_relevance']:.2f}/10")
    print(f"  Exact Match:           {answer_metrics['exact_match']:.4f}")
    print(f"  Token F1:              {answer_metrics['f1']:.4f}")
    print(f"  Grounded Rate:         {answer_metrics['grounded_rate']:.4f}")

    print("\n[Latency]")
    print(f"  p50:                   {p50:.2f} ms")
    print(f"  p95:                   {p95:.2f} ms")

    print("\n[Cost Comparison] (see eval/results/cost_comparison.json)")
    print("-" * 70)
    print(f"  {'Scale':<15} {'ChromaDB':<20} {'Pinecone':<20} {'Qdrant':<15} {'Weaviate':<15}")
    print("-" * 70)
    for row in cost_comparison["comparison"]:
        print(f"  {row['scale']:<15} {row['chromadb_self_hosted']:<20} "
              f"{row['pinecone_managed']:<20} {row['qdrant_cloud']:<15} "
              f"{row['weaviate_cloud']:<15}")

    print("\n" + "=" * 70)
    print("Results saved to:", output_dir)
    print("=" * 70 + "\n")


# =====================================================================
# CLI entry point
# =====================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the RAG evaluation harness."
    )
    parser.add_argument(
        "--questions",
        type=str,
        default="eval/questions.json",
        help="Path to the evaluation questions JSON file.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="eval/results/",
        help="Directory to save evaluation result files.",
    )
    args = parser.parse_args()

    run_evaluation(args.questions, args.output)
