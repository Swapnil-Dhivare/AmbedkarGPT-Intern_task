# AmbedkarGPT — RAG Prototype & Evaluation Framework

This repository contains the implementation for the AmbedkarGPT internship tasks:
- A functional Retrieval-Augmented Generation (RAG) pipeline
- A command-line Q&A system
- An evaluation engine for retrieval and answer quality
- A 25-question benchmark dataset and results analysis

---

## Project structure

AmbedkarGPT/
- corpus/                    — 6 Ambedkar documents (speech1.txt … speech6.txt)  
- rag_system.py              — Core RAG pipeline (chunking, embeddings, retrieval, LLM)  
- qa_cli.py                  — CLI Q&A tool (Assignment 1)  
- evaluation.py              — Evaluation framework (Assignment 2)  
- test_dataset.json          — 25-question benchmark dataset  
- test_results.json          — Generated evaluation results  
- results_analysis.md        — Analysis & recommendations  
- requirements.txt           — Python dependencies  
- README.md                  — This file

---

## Summary

Assignment 1 builds a simple RAG prototype:
- Loads documents and chunks text
- Creates embeddings (MiniLM-L6)
- Stores embeddings in an in-memory vector store
- Retrieves relevant chunks and uses an LLM (Ollama or OpenAI) to answer questions

Assignment 2 adds an evaluation framework:
- Retrieval metrics: Hit Rate, Precision@K, MRR
- Answer quality: ROUGE-L, BLEU, relevance, faithfulness
- Semantic metrics: cosine similarity of embeddings
- Experiments with chunk sizes (small/medium/large)

---

## Installation

1. Create and activate a virtual environment:
```bash
python -m venv venv
source venv/bin/activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. (Optional) Download NLTK tokenizers required by the evaluation:
```bash
python - <<'PY'
import nltk
nltk.download('punkt')
try:
    nltk.download('punkt_tab')
except:
    pass
PY
```

---

## Assignment 1 — Q&A CLI

Run the Q&A CLI against the corpus:
```bash
python qa_cli.py --corpus=corpus/
```

Example:
- Q> What does Ambedkar say about the Dhamma in Document 2?

The CLI retrieves relevant chunks and prompts the LLM to generate a grounded answer.

Notes:
- Supported LLM backends: OpenAI or Ollama
- Embeddings: MiniLM-L6
- Vector store: in-memory (embeddings cached for speed)

---

## Assignment 2 — Evaluation

Modes:
- retrieval — runs only retrieval metrics (fast)
- full      — runs full evaluation including LLM-generated answers (slower)

Run retrieval-only:
```bash
python evaluation.py --mode=retrieval
```

Run full evaluation:
- Using OpenAI:
```bash
export OPENAI_API_KEY="your-key"
python evaluation.py --mode=full
```
- Using Ollama:
```bash
ollama serve &
python evaluation.py --mode=full
```

Outputs:
- `test_results.json`
- `results_analysis.md`

---

## Results & Findings (summary)

- Best chunking strategy: Medium chunks (500–600 chars) often give the best trade-off (retrieval accuracy, ROUGE-L, fewer hallucinations).
- Recommended evaluation settings: Use deterministic LLM settings (e.g., temperature=0), quote source sentences in prompts, and consider persistent vector stores (ChromaDB) for production.
- Common failure modes: wrong document retrieval, low-faithfulness answers, hallucinations on unanswerable queries, paraphrase-induced BLEU drops.

---

## Notes & Recommendations

- The pipeline is modular and designed to be extensible.
- For reproducible evaluation, cache embeddings and fix LLM randomness.
- Consider adding NLI-based factuality checks and persistent vector stores for larger corpora.

---
