#!/usr/bin/env python3
"""
qa_cli.py — Phase 1 / Phase 2 Command-Line Q&A System

Loads ALL .txt documents inside the provided corpus directory,
builds embeddings + vector store, retrieves relevant chunks,
and generates answers using your RAGSystem (manual QA mode).

Usage:
    python qa_cli.py --corpus=corpus/

Optional:
    export OPENAI_API_KEY="sk-...."   # to use OpenAI instead of Ollama

After loading, type questions interactively.
Type "exit" or "quit" to stop.
"""

import argparse
import os
import sys

try:
    from rag_system import RAGSystem
except Exception as e:
    raise RuntimeError("Could not import rag_system.RAGSystem. "
                       "Ensure rag_system.py is in the same folder.") from e


def find_corpus_dir(path: str) -> str:
    """Ensure the path is a valid directory containing .txt files."""
    if not path:
        raise FileNotFoundError("No --corpus path provided.")

    if not os.path.isdir(path):
        raise FileNotFoundError(f"Corpus directory does not exist: {path}")

    txts = [f for f in os.listdir(path) if f.lower().endswith(".txt")]
    if not txts:
        raise FileNotFoundError(f"No .txt files found inside: {path}")

    return path


def load_all_texts_into_temp_dir(corpus_dir: str) -> str:
    """
    RAGSystem expects a folder of text files.
    If corpus_dir is already such a folder, we simply use it.
    """
    return corpus_dir  # simple and clean


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=str, required=True,
                        help="Path to the folder containing speech1.txt ... speech6.txt")
    parser.add_argument("--chunk_size", type=int, default=800)
    parser.add_argument("--chunk_overlap", type=int, default=100)
    parser.add_argument("--top_k", type=int, default=4)
    args = parser.parse_args()

    # Validate corpus
    corpus_dir = find_corpus_dir(args.corpus)
    print(f"\nUsing corpus directory: {corpus_dir}\n")

    # Load into RAGSystem
    rag = RAGSystem(embedding_device=None)

    # 1. Load all documents
    docs = rag.load_docs(corpus_dir)

    # 2. Create chunks
    chunks = rag.create_chunks(docs, chunk_size=args.chunk_size,
                               chunk_overlap=args.chunk_overlap)

    # 3. Build vector store
    vs = rag.setup_vector_store(chunks)

    # 4. Initialize LLM (OpenAI if key exists, else Ollama)
    if os.environ.get("OPENAI_API_KEY"):
        print("Using OpenAI for answering.\n")
    else:
        print("Using local Ollama (ensure ollama server is running).\n")

    try:
        llm = rag.create_qa_chain_manual("mistral")
    except Exception as e:
        print("Could not initialize LLM:", e)
        sys.exit(1)

    # 5. Interactive Q&A loop
    print("Ready. Ask questions about ANY document in the corpus.\n")
    print("Type 'exit' or 'quit' to leave.\n")

    try:
        while True:
            q = input("Q> ").strip()
            if q.lower() in {"exit", "quit"}:
                print("\nGoodbye!")
                break
            if not q:
                continue

            answer, contexts = rag.run_query_manual(llm, q, top_k=args.top_k)

            print("\nAnswer:\n", answer, "\n")
            print("Retrieved contexts:")
            for i, c in enumerate(contexts, start=1):
                src = c.metadata.get("source", "?")
                score = c.metadata.get("_score", None)
                print(f"  {i}. source={src}, score={score}")
            print("\n---\n")

    except KeyboardInterrupt:
        print("\nInterrupted. Exiting.")


if __name__ == "__main__":
    main()

