"""
evaluator.py  —  RAG + LLM Evaluation Engine
=============================================
8 Metrics (no external API needed — all local):

RETRIEVAL METRICS
  1. Hit Rate          — did ANY chunk contain relevant info?
  2. Context Recall    — how much of the expected answer is covered by chunks?
  3. Context Precision — what fraction of retrieved chunks were actually useful?
  4. MRR              — was the best chunk ranked first? (Mean Reciprocal Rank)

GENERATION METRICS
  5. Faithfulness      — does the LLM answer stick to what the chunks say?
  6. Answer Relevance  — does the answer actually address the question?
  7. Semantic Similarity — how close is the answer to the expected answer?
  8. Keyword Coverage  — do key terms from expected answer appear in response?

OVERALL
  9. RAG Score         — weighted combination (0.0 – 1.0)
"""

from __future__ import annotations
import re, os, sys
from dataclasses import dataclass, field, asdict
from typing import List
from datetime import datetime

from sentence_transformers import SentenceTransformer, util as st_util


# ── Singleton embedder ────────────────────────────────────────────────────────
_embedder: SentenceTransformer | None = None

def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        print("📦 Loading embedding model for evaluation…")
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
        print("✅ Embedder ready.")
    return _embedder


# ── Data classes ──────────────────────────────────────────────────────────────
@dataclass
class EvalSample:
    question:         str
    expected_answer:  str
    retrieved_chunks: List[str]
    generated_answer: str
    chunk_distances:  List[float] = field(default_factory=list)
    chunk_sources:    List[str]   = field(default_factory=list)

@dataclass
class MetricResult:
    name:        str
    score:       float    # 0.0 – 1.0
    explanation: str

@dataclass
class EvalResult:
    question:          str
    expected_answer:   str
    generated_answer:  str
    metrics:           List[MetricResult]
    rag_score:         float
    passed:            bool
    retrieved_chunks:  List[str]
    chunk_distances:   List[float]
    chunk_sources:     List[str]
    timestamp:         str = field(default_factory=lambda: datetime.utcnow().isoformat())

    def to_dict(self) -> dict:
        return asdict(self)


# ── Metric weights ────────────────────────────────────────────────────────────
WEIGHTS = {
    "Hit Rate":            0.15,
    "Context Recall":      0.20,
    "Context Precision":   0.10,
    "MRR":                 0.05,
    "Faithfulness":        0.20,
    "Answer Relevance":    0.10,
    "Semantic Similarity": 0.15,
    "Keyword Coverage":    0.05,
}
PASS_THRESHOLD = 0.60


# ── Individual metrics ────────────────────────────────────────────────────────

def metric_hit_rate(s: EvalSample) -> MetricResult:
    """Did ANY retrieved chunk contain relevant info?"""
    if not s.retrieved_chunks:
        return MetricResult("Hit Rate", 0.0, "No chunks retrieved.")
    emb      = get_embedder()
    ans_emb  = emb.encode(s.expected_answer, convert_to_tensor=True)
    best_sim = max(
        float(st_util.cos_sim(ans_emb, emb.encode(c, convert_to_tensor=True)))
        for c in s.retrieved_chunks
    )
    hit   = best_sim >= 0.30
    score = 1.0 if hit else 0.0
    return MetricResult("Hit Rate", score,
        f"Best chunk similarity={best_sim:.3f}. {'✅ HIT' if hit else '❌ MISS'} (threshold=0.30)")


def metric_context_recall(s: EvalSample) -> MetricResult:
    """What fraction of the expected answer is covered by retrieved chunks?"""
    if not s.retrieved_chunks:
        return MetricResult("Context Recall", 0.0, "No chunks retrieved.")
    context   = " ".join(s.retrieved_chunks).lower()
    sentences = [x.strip() for x in re.split(r'[.!?]', s.expected_answer) if len(x.strip()) > 10]
    if not sentences:
        sentences = [s.expected_answer]
    found = 0
    for sent in sentences:
        words = [w for w in sent.lower().split() if len(w) > 4]
        if not words:
            continue
        if sum(1 for w in words if w in context) / len(words) >= 0.5:
            found += 1
    score = found / len(sentences)
    return MetricResult("Context Recall", round(score, 3),
        f"{found}/{len(sentences)} expected answer sentences covered by context.")


def metric_context_precision(s: EvalSample) -> MetricResult:
    """What fraction of retrieved chunks were actually relevant?"""
    if not s.retrieved_chunks:
        return MetricResult("Context Precision", 0.0, "No chunks retrieved.")
    emb       = get_embedder()
    q_emb     = emb.encode(s.question, convert_to_tensor=True)
    relevant  = sum(
        1 for c in s.retrieved_chunks
        if float(st_util.cos_sim(q_emb, emb.encode(c, convert_to_tensor=True))) >= 0.35
    )
    score = relevant / len(s.retrieved_chunks)
    return MetricResult("Context Precision", round(score, 3),
        f"{relevant}/{len(s.retrieved_chunks)} chunks relevant to question (threshold=0.35).")


def metric_mrr(s: EvalSample) -> MetricResult:
    """Was the most relevant chunk ranked early?"""
    if not s.retrieved_chunks:
        return MetricResult("MRR", 0.0, "No chunks retrieved.")
    emb     = get_embedder()
    ans_emb = emb.encode(s.expected_answer, convert_to_tensor=True)
    for rank, chunk in enumerate(s.retrieved_chunks, 1):
        sim = float(st_util.cos_sim(ans_emb, emb.encode(chunk, convert_to_tensor=True)))
        if sim >= 0.30:
            score = round(1.0 / rank, 3)
            return MetricResult("MRR", score,
                f"First relevant chunk at rank {rank} (sim={sim:.3f}). Score=1/{rank}={score}")
    return MetricResult("MRR", 0.0, "No chunk similar enough to expected answer found.")


def metric_faithfulness(s: EvalSample) -> MetricResult:
    """Does the LLM answer stay within what the context actually says?"""
    if not s.generated_answer.strip():
        return MetricResult("Faithfulness", 0.0, "No answer generated.")
    not_found = ["could not find", "not in the", "check with your hr", "not available", "couldn't find"]
    if any(p in s.generated_answer.lower() for p in not_found):
        return MetricResult("Faithfulness", 1.0,
            "Answer correctly says info not found — fully faithful to context.")
    if not s.retrieved_chunks:
        return MetricResult("Faithfulness", 0.0, "No context to verify against.")
    emb       = get_embedder()
    ctx_emb   = emb.encode(" ".join(s.retrieved_chunks), convert_to_tensor=True)
    sentences = [x.strip() for x in re.split(r'[.!?\n]', s.generated_answer) if len(x.strip()) > 15]
    if not sentences:
        sentences = [s.generated_answer]
    grounded = sum(
        1 for sent in sentences
        if float(st_util.cos_sim(emb.encode(sent, convert_to_tensor=True), ctx_emb)) >= 0.35
    )
    score = grounded / len(sentences)
    return MetricResult("Faithfulness", round(score, 3),
        f"{grounded}/{len(sentences)} answer sentences grounded in retrieved context.")


def metric_answer_relevance(s: EvalSample) -> MetricResult:
    """Does the answer actually address the question?"""
    if not s.generated_answer.strip():
        return MetricResult("Answer Relevance", 0.0, "No answer generated.")
    emb  = get_embedder()
    sim  = float(st_util.cos_sim(
        emb.encode(s.question, convert_to_tensor=True),
        emb.encode(s.generated_answer, convert_to_tensor=True),
    ))
    score = min(1.0, max(0.0, (sim - 0.10) / 0.60))
    return MetricResult("Answer Relevance", round(score, 3),
        f"Cosine similarity between question and answer: {sim:.3f}")


def metric_semantic_similarity(s: EvalSample) -> MetricResult:
    """How close is the generated answer to the expected (ground truth) answer?"""
    if not s.generated_answer.strip():
        return MetricResult("Semantic Similarity", 0.0, "No answer generated.")
    emb  = get_embedder()
    sim  = float(st_util.cos_sim(
        emb.encode(s.generated_answer, convert_to_tensor=True),
        emb.encode(s.expected_answer,  convert_to_tensor=True),
    ))
    score = min(1.0, max(0.0, (sim - 0.10) / 0.70))
    return MetricResult("Semantic Similarity", round(score, 3),
        f"Cosine similarity to expected answer: {sim:.3f}")


def metric_keyword_coverage(s: EvalSample) -> MetricResult:
    """Do important keywords from the expected answer appear in the response?"""
    if not s.generated_answer.strip():
        return MetricResult("Keyword Coverage", 0.0, "No answer generated.")
    stopwords = {"about","their","these","there","which","would","could","should",
                 "might","shall","while","where","after","before","under","other"}
    keywords  = [w.lower() for w in re.findall(r'\b\w{5,}\b', s.expected_answer)
                 if w.lower() not in stopwords]
    if not keywords:
        return MetricResult("Keyword Coverage", 1.0, "No significant keywords to check.")
    gen_lower = s.generated_answer.lower()
    found     = sum(1 for kw in keywords if kw in gen_lower)
    score     = found / len(keywords)
    return MetricResult("Keyword Coverage", round(score, 3),
        f"{found}/{len(keywords)} expected keywords found in answer.")


# ── Main evaluation function ──────────────────────────────────────────────────
METRIC_FNS = [
    metric_hit_rate,
    metric_context_recall,
    metric_context_precision,
    metric_mrr,
    metric_faithfulness,
    metric_answer_relevance,
    metric_semantic_similarity,
    metric_keyword_coverage,
]

def evaluate_sample(sample: EvalSample) -> EvalResult:
    metrics   = [fn(sample) for fn in METRIC_FNS]
    rag_score = round(sum(m.score * WEIGHTS.get(m.name, 0.0) for m in metrics), 3)
    return EvalResult(
        question=sample.question,
        expected_answer=sample.expected_answer,
        generated_answer=sample.generated_answer,
        metrics=metrics,
        rag_score=rag_score,
        passed=rag_score >= PASS_THRESHOLD,
        retrieved_chunks=sample.retrieved_chunks,
        chunk_distances=sample.chunk_distances,
        chunk_sources=sample.chunk_sources,
    )


# ── Terminal print helpers ────────────────────────────────────────────────────
def print_eval_result(r: EvalResult, verbose: bool = True):
    icon = "✅ PASS" if r.passed else "❌ FAIL"
    print(f"\n{'═'*68}")
    print(f"  {icon}   RAG Score: {r.rag_score:.3f} / 1.000  (pass ≥ {PASS_THRESHOLD})")
    print(f"{'═'*68}")
    print(f"  Q: {r.question}")
    print(f"  Expected : {r.expected_answer[:110]}")
    print(f"  Got      : {r.generated_answer[:110]}")
    if verbose:
        print(f"{'─'*68}")
        print(f"  {'METRIC':<24} {'SCORE':>6}  {'BAR':<12}  EXPLANATION")
        print(f"  {'─'*24} {'─'*6}  {'─'*12}  {'─'*28}")
        for m in r.metrics:
            bar  = "█" * int(m.score * 10) + "░" * (10 - int(m.score * 10))
            icon2 = "🟢" if m.score >= 0.7 else "🟡" if m.score >= 0.4 else "🔴"
            print(f"  {icon2} {m.name:<22} {m.score:>5.3f}  {bar}  {m.explanation}")
    if r.retrieved_chunks:
        print(f"{'─'*68}")
        print(f"  📚 Retrieved {len(r.retrieved_chunks)} chunks:")
        for i, (chunk, dist, src) in enumerate(zip(
            r.retrieved_chunks,
            r.chunk_distances or [0.0]*len(r.retrieved_chunks),
            r.chunk_sources   or ["?"]*len(r.retrieved_chunks),
        ), 1):
            rel = "🟢 High" if dist < 0.25 else "🟡 Med" if dist < 0.45 else "🔴 Low"
            print(f"    [{i}] {rel} dist={dist:.4f} | {src}")
            print(f"        \"{chunk[:100].replace(chr(10),' ')}…\"")
    print(f"{'═'*68}")


def print_batch_summary(results: List[EvalResult]):
    if not results:
        return
    passed    = sum(1 for r in results if r.passed)
    avg_score = sum(r.rag_score for r in results) / len(results)
    metric_avgs: dict[str, list[float]] = {}
    for r in results:
        for m in r.metrics:
            metric_avgs.setdefault(m.name, []).append(m.score)

    print(f"\n{'═'*68}")
    print(f"  📊  EVALUATION SUMMARY  —  {len(results)} test cases")
    print(f"{'═'*68}")
    print(f"  Overall RAG Score : {avg_score:.3f}")
    print(f"  Pass Rate         : {passed}/{len(results)}  ({100*passed//len(results)}%)")
    grade = "🟢 Good" if avg_score >= 0.7 else "🟡 Fair" if avg_score >= 0.5 else "🔴 Needs work"
    print(f"  System Grade      : {grade}")
    print(f"{'─'*68}")
    print(f"  {'METRIC':<24} {'AVG':>6}  {'BAR':<12}  VERDICT")
    print(f"  {'─'*24} {'─'*6}  {'─'*12}  {'─'*20}")
    for name, scores in metric_avgs.items():
        avg  = sum(scores) / len(scores)
        bar  = "█" * int(avg * 10) + "░" * (10 - int(avg * 10))
        icon = "🟢 Good" if avg >= 0.7 else "🟡 Fair" if avg >= 0.4 else "🔴 Poor"
        print(f"  {name:<24} {avg:>5.3f}  {bar}  {icon}")
    print(f"{'═'*68}\n")
