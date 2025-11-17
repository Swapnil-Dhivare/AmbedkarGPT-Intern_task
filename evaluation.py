#!/usr/bin/env python3
"""
evaluation.py

Comprehensive evaluator for the Ambedkar RAG system.

Features:
 - Tests three chunking strategies (small/medium/large)
 - Computes retrieval metrics: Hit Rate, MRR, Precision@K
 - Computes answer-quality metrics: ROUGE-L, BLEU, Answer Relevance (cosine), Faithfulness (heuristic)
 - Caches embeddings per chunk strategy to ./eval_cache to avoid recompute
 - Writes per-question results to test_results.json and summary to results_analysis.md

Usage:
    python evaluation.py --mode=retrieval         # quick retrieval-only run
    python evaluation.py --mode=full              # full run (generations -> slower)
    python evaluation.py --mode=full --sample 5   # full run but only first 5 Qs
    python evaluation.py --help

Requirements (install into venv):
    pip install -U sentence-transformers rouge-score nltk scikit-learn numpy scipy nltk tqdm nltk
    (also: ragas if you want advanced metrics; optional)
"""

import os
import sys
import json
import time
import argparse
import hashlib
from typing import List, Dict, Any, Tuple, Optional

import numpy as np
import math
from tqdm import tqdm

# metrics
import nltk
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from sklearn.metrics.pairwise import cosine_similarity

# try import ragas (optional) - not required
try:
    import ragas
    _HAS_RAGAS = True
except Exception:
    _HAS_RAGAS = False

# Import your RAG system (must exist)
try:
    from rag_system import RAGSystem, Document
except Exception as e:
    raise RuntimeError("Could not import RAGSystem from rag_system.py. Ensure rag_system.py is present.") from e

# ensure nltk data
try:
    nltk.data.find("tokenizers/punkt")
except Exception:
    nltk.download("punkt", quiet=True)

# ROUGE-L scorer (we'll compute rougeL using rouge_scorer's rougeL)
_ROUGE = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
_SMOOTHER = SmoothingFunction().method2

# ----------------- metric helpers -----------------

def normalize_text(s: Optional[str]) -> str:
    if s is None:
        return ""
    return " ".join(s.strip().lower().split())

def exact_match(a: str, b: str) -> bool:
    return normalize_text(a) == normalize_text(b)

def rouge_l_f1(hyp: str, ref: str) -> float:
    if not hyp or not ref:
        return 0.0
    scores = _ROUGE.score(ref, hyp)
    return scores["rougeL"].fmeasure

def bleu_score(hyp: str, ref: str) -> float:
    if not hyp or not ref:
        return 0.0
    ref_tokens = [nltk.word_tokenize(ref.lower())]
    hyp_tokens = nltk.word_tokenize(hyp.lower())
    try:
        return sentence_bleu(ref_tokens, hyp_tokens, smoothing_function=_SMOOTHER)
    except Exception:
        return 0.0

def embed_texts(embedding_model, texts: List[str]) -> np.ndarray:
    """
    embedding_model: should have embed_documents(list[str]) -> list[list[float]]
    """
    embs = embedding_model.embed_documents(texts)
    return np.array(embs, dtype=np.float32)

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    # a,b are 1-D arrays
    if a is None or b is None:
        return 0.0
    a = a.reshape(1, -1)
    b = b.reshape(1, -1)
    sim = cosine_similarity(a, b)[0][0]
    return float(sim)

# ----------------- retrieval metrics -----------------

def precision_at_k(retrieved: List[str], gt: List[str], k: int) -> float:
    if k <= 0:
        return 0.0
    retrieved_k = retrieved[:k]
    if not retrieved_k:
        return 0.0
    hits = sum(1 for r in retrieved_k if r and r.lower() in [g.lower() for g in gt])
    return hits / float(k)

def hit_rate(retrieved: List[str], gt: List[str], k: int) -> int:
    # returns 1 if any gt in top-k retrieved, else 0
    if not gt:
        return 0
    retrieved_k = [r.lower() for r in (retrieved[:k] or []) if r]
    for g in gt:
        if g.lower() in retrieved_k:
            return 1
    return 0

def mrr_score(retrieved: List[str], gt: List[str], k: int) -> float:
    # reciprocal rank for first correct result in top-k
    if not gt:
        return 0.0
    retrieved_k = [r.lower() for r in (retrieved[:k] or []) if r]
    for idx, r in enumerate(retrieved_k, start=1):
        for g in gt:
            if g.lower() == r:
                return 1.0 / idx
    return 0.0

# ----------------- faithfulness heuristic -----------------
def faithfulness_score(pred: str, retrieved_texts: List[str], embedding_model, threshold: float = 0.65) -> float:
    """
    Heuristic: split predicted answer into sentences, embed each sentence,
    check if each sentence has a retrieved context with cosine similarity >= threshold.
    Score = fraction of sentences with at least one supporting context.
    (Not perfect, but useful proxy.)
    """
    if not pred:
        return 0.0
    sents = nltk.sent_tokenize(pred)
    if len(sents) == 0:
        return 0.0
    # embed sentences and retrieve contexts embeddings
    sent_embs = embedding_model.model.encode(sents, show_progress_bar=False)
    ctx_embs = embedding_model.model.encode(retrieved_texts, show_progress_bar=False) if retrieved_texts else np.zeros((0, sent_embs.shape[1]))
    if ctx_embs.shape[0] == 0:
        return 0.0
    supported = 0
    for se in sent_embs:
        # compute max cosine similarity to any ctx
        sims = cosine_similarity(se.reshape(1, -1), ctx_embs)[0]
        if np.max(sims) >= threshold:
            supported += 1
    return supported / len(sents)

# ----------------- utility: build concatenated context -----------------
def concat_retrieved_texts(retrieved_docs: List[Document], max_chars: int = 1500) -> str:
    pieces = []
    for d in retrieved_docs:
        pieces.append(getattr(d, "page_content", "")[:1000])
    text = "\n\n---\n\n".join(pieces)
    return text[:max_chars]

# ----------------- caching for embeddings -----------------
CACHE_DIR = "eval_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

def strategy_cache_key(chunk_size: int, overlap: int, corpus_dir: str) -> str:
    # small fingerprint
    files = sorted([f for f in os.listdir(corpus_dir) if f.lower().endswith(".txt")])
    m = hashlib.sha256()
    m.update(str(chunk_size).encode())
    m.update(str(overlap).encode())
    for f in files:
        m.update(f.encode())
        try:
            m.update(str(os.path.getsize(os.path.join(corpus_dir, f))).encode())
        except Exception:
            pass
    return m.hexdigest()

def save_embedding_cache(key: str, texts: List[str], metadata: List[Dict[str, Any]], embeddings: np.ndarray):
    np.savez_compressed(os.path.join(CACHE_DIR, key + ".npz"), embeddings=embeddings)
    with open(os.path.join(CACHE_DIR, key + ".texts.json"), "w", encoding="utf-8") as fh:
        json.dump(texts, fh, ensure_ascii=False)
    with open(os.path.join(CACHE_DIR, key + ".meta.json"), "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, ensure_ascii=False)

def load_embedding_cache(key: str):
    p = os.path.join(CACHE_DIR, key + ".npz")
    if not os.path.isfile(p):
        return None
    arr = np.load(p)
    embeddings = arr["embeddings"]
    with open(os.path.join(CACHE_DIR, key + ".texts.json"), "r", encoding="utf-8") as fh:
        texts = json.load(fh)
    with open(os.path.join(CACHE_DIR, key + ".meta.json"), "r", encoding="utf-8") as fh:
        metadata = json.load(fh)
    return embeddings, texts, metadata

# ----------------- main evaluation flow -----------------

def evaluate(test_file: str = "test_dataset.json",
             corpus_dir: str = "corpus",
             chunk_sizes: List[int] = [250, 550, 900],
             chunk_overlap: int = 100,
             top_k: int = 4,
             mode: str = "retrieval",
             sample: int = 0,
             output_results: str = "test_results.json",
             analysis_md: str = "results_analysis.md"):
    """
    mode: 'retrieval' or 'full'
    """
    assert mode in ("retrieval", "full")
    # load test dataset
    with open(test_file, "r", encoding="utf-8") as fh:
        test_json = json.load(fh)
    test_qs = test_json.get("test_questions", [])
    if sample and sample > 0:
        test_qs = test_qs[:sample]

    final_results = {"meta": {"chunk_sizes": chunk_sizes, "top_k": top_k, "mode": mode}, "per_strategy": {}}

    for cs in chunk_sizes:
        print(f"\n[*] Strategy chunk_size={cs} overlap={chunk_overlap} ...")
        start = time.time()

        # init rag
        rag = RAGSystem(embedding_device=None)

        # load docs
        docs = rag.load_docs(corpus_dir)
        print(f"  loaded {len(docs)} docs")

        # chunk
        chunks = rag.create_chunks(docs, chunk_size=cs, chunk_overlap=chunk_overlap)
        print(f"  created {len(chunks)} chunks")

        cachekey = strategy_cache_key(cs, chunk_overlap, corpus_dir)
        cached = load_embedding_cache(cachekey)
        if cached is not None:
            emb_arr, cached_texts, cached_meta = cached
            print("  loaded embeddings from cache")
            # create simple vector store from embeddings and cached docs
            chunk_docs = [Document(page_content=t, metadata=m) for t, m in zip(cached_texts, cached_meta)]
            # build simple vector store via rag.setup_vector_store if available, but rag.setup_vector_store will recompute embeddings
            # Instead, if rag has SimpleVectorStore available, we can create it directly. To keep compatibility we set rag.vector_store using setup_vector_store
            # We'll instead use rag.embeddings (create a lightweight embeddings instance) and rag.vector_store from setup_vector_store is simpler: rebuild
            # For simplicity, rebuild vector store using rag.setup_vector_store for correct behavior
            rag.vector_store = rag.setup_vector_store(chunks)  # may recompute if no caching of embeddings used in rag
            # Note: caching is primarily for external caching; we keep it straightforward
        else:
            # setup vector store (will compute embeddings)
            rag.vector_store = rag.setup_vector_store(chunks)
            # attempt to cache embeddings & chunk texts & meta if vector store exposes embeddings
            try:
                vs = rag.vector_store
                emb_arr = getattr(vs, "embeddings", None) or getattr(vs, "embeddings_array", None)
                if emb_arr is None:
                    # if vector store stores as .embeddings numpy array:
                    emb_arr = np.array(getattr(vs, "embeddings", []), dtype=np.float32)
                texts_cache = [c.page_content for c in chunks]
                meta_cache = [getattr(c, "metadata", {}) or {} for c in chunks]
                save_embedding_cache(cachekey, texts_cache, meta_cache, emb_arr)
                print("  saved embeddings cache")
            except Exception as e:
                print("  warning: failed to save cache:", e)

        # build retriever wrapper
        retriever = rag.vector_store.as_retriever(k=top_k)

        # LLM handle for full mode
        llm = None
        if mode == "full":
            try:
                llm = rag.create_qa_chain_manual("mistral")
            except Exception as e:
                print("  warning: LLM init failed, switching to retrieval-only:", e)
                llm = None

        # per-question evaluation
        per_q = []
        # retrieval aggregates
        sum_mrr = 0.0
        sum_hit = 0
        sum_prec_k = 0.0
        sum_cosine = 0.0
        sum_bleu = 0.0
        sum_rouge_l = 0.0
        sum_faith = 0.0
        exact_match_count = 0

        for qinfo in tqdm(test_qs, desc=f"  evaluating qs (cs={cs})"):
            qid = qinfo.get("id")
            qtext = qinfo.get("question")
            gt = qinfo.get("ground_truth", "")
            gt_srcs = qinfo.get("source_documents", []) or []
            answerable = bool(qinfo.get("answerable", True))

            # retrieval
            try:
                retrieved_docs = retriever.get_relevant_documents(qtext)
            except Exception:
                # fallback to manual retrieval using embeddings and rag.embeddings
                qemb = rag.embeddings.embed_query(qtext)
                qv = np.array(qemb, dtype=np.float32)
                qv = qv / (np.linalg.norm(qv) or 1.0)
                sims = rag.vector_store.normed.dot(qv)
                idxs = np.argsort(-sims)[:top_k]
                retrieved_docs = []
                for i in idxs:
                    d = rag.vector_store.documents[i]
                    md = dict(getattr(d, "metadata", {}) or {})
                    md["_score"] = float(sims[i])
                    retrieved_docs.append(Document(page_content=d.page_content, metadata=md))

            retrieved_srcs = [ (getattr(d, "metadata", {}) or {}).get("source", "") for d in retrieved_docs ]
            # retrieval metrics
            hit = hit_rate(retrieved_srcs, gt_srcs, top_k)
            rr = mrr_score(retrieved_srcs, gt_srcs, top_k)
            preck = precision_at_k(retrieved_srcs, gt_srcs, top_k)

            sum_hit += hit
            sum_mrr += rr
            sum_prec_k += preck

            # concat retrieved texts for generation/context
            ctx_text = concat_retrieved_texts(retrieved_docs)

            # generation if requested and LLM exists
            pred_answer = None
            rouge_l = None
            bleu = None
            cosine_ans_gt = None
            faith = None
            ematch = False

            if mode == "full" and llm is not None:
                try:
                    pred_answer, used_ctxs = rag.run_query_manual(llm, qtext, top_k=top_k)
                    pred_answer = str(pred_answer).strip()
                except Exception as e:
                    pred_answer = ""
                # metrics vs ground truth
                rouge_l = rouge_l_f1(pred_answer, gt)
                bleu = bleu_score(pred_answer, gt)
                # embeddings similarity: pred vs gt
                try:
                    # use rag.embeddings.model for speed (SentenceTransformer API)
                    pred_emb = rag.embeddings.model.encode([pred_answer], show_progress_bar=False)[0]
                    gt_emb = rag.embeddings.model.encode([gt], show_progress_bar=False)[0]
                    cosine_ans_gt = float(cosine_similarity(pred_emb.reshape(1, -1), gt_emb.reshape(1, -1))[0][0])
                except Exception:
                    cosine_ans_gt = 0.0
                # faithfulness heuristic: check sentences in pred are supported by retrieved contexts
                try:
                    ctxs_texts = [d.page_content for d in retrieved_docs]
                    faith = faithfulness_score(pred_answer, ctxs_texts, rag.embeddings, threshold=0.65)
                except Exception:
                    faith = 0.0
                ematch = exact_match(pred_answer, gt)

                # accumulate
                sum_rouge_l = locals().get("sum_rouge_l", 0.0) + (rouge_l or 0.0)
                sum_bleu += (bleu or 0.0)
                sum_cosine += (cosine_ans_gt or 0.0)
                sum_faith += (faith or 0.0)
                exact_match_count += 1 if ematch else 0

            per_q.append({
                "id": qid,
                "question": qtext,
                "ground_truth": gt,
                "answerable": answerable,
                "retrieved_sources": retrieved_srcs,
                "retrieval_hit_topk": hit,
                "mrr": rr,
                "precision_at_k": preck,
                "predicted_answer": pred_answer,
                "rouge_l": rouge_l,
                "bleu": bleu,
                "cosine_ans_gt": cosine_ans_gt,
                "faithfulness": faith,
                "exact_match": ematch
            })

        # aggregate summarization
        n = len(per_q) or 1
        summary = {
            "chunk_size": cs,
            "n_questions": n,
            "top_k": top_k,
            "hit_rate": sum_hit / n,
            "mrr": sum_mrr / n,
            "precision_at_k": sum_prec_k / n
        }
        if mode == "full":
            summary.update({
                "avg_rouge_l": (sum_rouge_l / n) if n else 0.0,
                "avg_bleu": (sum_bleu / n) if n else 0.0,
                "avg_cosine_ans_gt": (sum_cosine / n) if n else 0.0,
                "avg_faithfulness": (sum_faith / n) if n else 0.0,
                "exact_match_rate": (exact_match_count / n)
            })

        final_results["per_strategy"][str(cs)] = {"summary": summary, "per_question": per_q, "time_seconds": time.time() - start}
        print("  summary:", summary)

    # write JSON results
    with open(output_results, "w", encoding="utf-8") as fh:
        json.dump(final_results, fh, indent=2, ensure_ascii=False)

    # produce a human-readable analysis markdown stub
    with open(analysis_md, "w", encoding="utf-8") as fh:
        fh.write("# Evaluation Results Analysis\n\n")
        fh.write(f"**Mode**: {mode}\n\n")
        fh.write("## Per-strategy summaries\n\n")
        for cs, data in final_results["per_strategy"].items():
            fh.write(f"### Chunk size {cs}\n\n")
            fh.write("Summary:\n\n")
            for k, v in data["summary"].items():
                fh.write(f"- {k}: {v}\n")
            fh.write("\n\n")

    print(f"\nWrote results to {output_results} and analysis to {analysis_md}")

# ----------------- CLI -----------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_file", default="test_dataset.json")
    parser.add_argument("--corpus_dir", default="corpus")
    parser.add_argument("--strategies", default="250,550,900", help="comma-separated chunk sizes")
    parser.add_argument("--overlap", type=int, default=100)
    parser.add_argument("--top_k", type=int, default=4)
    parser.add_argument("--mode", choices=["retrieval", "full"], default="retrieval")
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--out_json", default="test_results.json")
    parser.add_argument("--out_md", default="results_analysis.md")
    args = parser.parse_args()

    strategies = [int(x) for x in args.strategies.split(",") if x.strip()]
    evaluate(test_file=args.test_file,
             corpus_dir=args.corpus_dir,
             chunk_sizes=strategies,
             chunk_overlap=args.overlap,
             top_k=args.top_k,
             mode=args.mode,
             sample=args.sample,
             output_results=args.out_json,
             analysis_md=args.out_md)

