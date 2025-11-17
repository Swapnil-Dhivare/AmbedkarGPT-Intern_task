# rag_system.py
"""
RAG system (Option 1) — Manual QA fallback that does retrieval + direct LLM call.
- Uses sentence-transformers/all-MiniLM-L6-v2 for embeddings (GPU auto-detected).
- Uses a simple in-memory vector store (no Chroma required).
- Uses Ollama LLM wrapper if available; otherwise raises a helpful error.
- Contains two manual methods:
    - create_qa_chain_manual(self, ollama_model_name="mistral") -> llm handle
    - run_query_manual(self, llm, question, top_k=4) -> (answer, retrieved_docs)

Requirements:
    pip install sentence-transformers langchain-text-splitters
Optional (if you want LangChain features):
    pip install -U langchain langchain-ollama
"""
import os
import logging
from typing import List, Tuple, Optional
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------- GPU detection ----------------
try:
    import torch

    _HAS_CUDA = torch.cuda.is_available()
except Exception:
    _HAS_CUDA = False

# ---------------- Document fallback ----------------
try:
    from langchain_core.documents import Document
except Exception:
    try:
        from langchain.schema import Document
    except Exception:
        try:
            from langchain.docstore.document import Document
        except Exception:
            class Document:
                def __init__(self, page_content: str, metadata: dict = None):
                    self.page_content = page_content
                    self.metadata = metadata or {}

# ---------------- Text splitter fallback ----------------
try:
    from langchain_text_splitters import CharacterTextSplitter
except Exception:
    try:
        from langchain.text_splitter import CharacterTextSplitter
    except Exception:
        class CharacterTextSplitter:
            def __init__(self, separator="\n\n", chunk_size=1000, chunk_overlap=200, length_function=len):
                self.separator = separator
                self.chunk_size = chunk_size
                self.chunk_overlap = chunk_overlap
                self.length_function = length_function

            def split_text(self, text: str):
                parts = []
                for block in text.split(self.separator):
                    block = block.strip()
                    if not block:
                        continue
                    if self.length_function(block) <= self.chunk_size:
                        parts.append(block)
                        continue
                    start = 0
                    L = self.length_function(block)
                    while start < L:
                        end = min(start + self.chunk_size, L)
                        parts.append(block[start:end])
                        start = end - self.chunk_overlap if end - self.chunk_overlap > start else end
                return parts

            def split_documents(self, docs):
                out = []
                for d in docs:
                    text = getattr(d, "page_content", "")
                    for p in self.split_text(text):
                        out.append(Document(page_content=p, metadata=getattr(d, "metadata", {})))
                return out

# ---------------- Embeddings (MiniLM, device auto) ----------------
try:
    from sentence_transformers import SentenceTransformer
except Exception as e:
    raise ImportError("Install sentence-transformers: pip install sentence-transformers") from e

class HuggingFaceEmbeddings:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: Optional[str] = None):
        if device is None:
            device = "cuda" if _HAS_CUDA else "cpu"
        # SentenceTransformer accepts device parameter
        self.model = SentenceTransformer(model_name, device=device)
        logger.info(f"SentenceTransformer loaded on device: {device}")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        arr = self.model.encode(texts, show_progress_bar=False)
        return [list(map(float, x)) for x in arr]

    def embed_query(self, text: str) -> List[float]:
        vec = self.model.encode([text], show_progress_bar=False)[0]
        return list(map(float, vec))

# ---------------- LLM (Ollama) ----------------
try:
    from langchain_community.llms import Ollama
except Exception:
    try:
        from langchain.llms import Ollama
    except Exception:
        Ollama = None
        logger.warning("Ollama not available. create_qa_chain_manual will raise if used.")

# ---------------- Simple In-Memory Vector Store ----------------
class SimpleVectorStore:
    def __init__(self, embeddings_array: np.ndarray, documents: List[Document]):
        self.embeddings = np.asarray(embeddings_array, dtype=np.float32)
        self.documents = documents
        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.normed = self.embeddings / norms

    @classmethod
    def from_documents(cls, documents: List[Document], embedding: HuggingFaceEmbeddings):
        texts = [d.page_content for d in documents]
        embs = embedding.embed_documents(texts)
        return cls(np.array(embs, dtype=np.float32), documents)

    def as_retriever(self, k: int = 4):
        store = self

        class Retriever:
            def __init__(self, store, k):
                self.store = store
                self.k = k

            def get_relevant_documents(self, query: str):
                if RAGSystem.global_embeddings is None:
                    return []
                q_emb = RAGSystem.global_embeddings.embed_query(query)
                qv = np.array(q_emb, dtype=np.float32)
                qnorm = np.linalg.norm(qv)
                if qnorm == 0:
                    qnorm = 1.0
                qv = qv / qnorm
                sims = store.normed.dot(qv)
                idxs = np.argsort(-sims)[: self.k]
                out = []
                for i in idxs:
                    d = store.documents[i]
                    md = dict(getattr(d, "metadata", {}) or {})
                    md["_score"] = float(sims[i])
                    out.append(Document(page_content=d.page_content, metadata=md))
                return out

        return Retriever(store, k)

# ---------------- RAG System ----------------
class RAGSystem:
    global_embeddings: Optional[HuggingFaceEmbeddings] = None

    def __init__(self, embedding_device: Optional[str] = None):
        self.embedding_device = embedding_device
        self.embeddings: Optional[HuggingFaceEmbeddings] = None
        self.vector_store: Optional[SimpleVectorStore] = None
        self.llm = None

    def load_docs(self, corpus_path: str) -> List[Document]:
        if not os.path.isdir(corpus_path):
            raise FileNotFoundError(f"Corpus path not found: {corpus_path}")
        filenames = sorted([f for f in os.listdir(corpus_path) if f.lower().endswith(".txt") and os.path.isfile(os.path.join(corpus_path, f))])
        docs: List[Document] = []
        for fname in filenames:
            with open(os.path.join(corpus_path, fname), "r", encoding="utf-8") as fh:
                txt = fh.read().strip()
            docs.append(Document(page_content=txt, metadata={"source": fname}))
        logger.info(f"Loaded {len(docs)} documents from {corpus_path}")
        return docs

    def create_chunks(self, docs: List[Document], chunk_size: int = 1000, chunk_overlap: int = 200) -> List[Document]:
        splitter = CharacterTextSplitter(separator="\n\n", chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        chunked: List[Document] = []
        for d in docs:
            try:
                parts = splitter.split_documents([d])
            except Exception:
                parts_text = splitter.split_text(d.page_content)
                parts = [Document(page_content=t, metadata=d.metadata) for t in parts_text]
            for i, p in enumerate(parts):
                meta = dict(getattr(p, "metadata", {}) or {})
                meta["chunk"] = i
                chunked.append(Document(page_content=p.page_content, metadata=meta))
        logger.info(f"Created {len(chunked)} chunks")
        return chunked

    def setup_vector_store(self, chunks: List[Document]) -> SimpleVectorStore:
        self.embeddings = HuggingFaceEmbeddings(device=self.embedding_device)
        RAGSystem.global_embeddings = self.embeddings
        vs = SimpleVectorStore.from_documents(chunks, self.embeddings)
        self.vector_store = vs
        logger.info(f"Built in-memory vector store with {len(chunks)} vectors")
        return vs

    # --- Manual QA: initialize LLM handle (Ollama) ---
    def create_qa_chain_manual(self, ollama_model_name: str = "mistral"):
        if Ollama is None:
            raise ImportError("Ollama LLM not available. Install langchain-ollama or provide another LLM.")
        self.llm = Ollama(model=ollama_model_name)
        return self.llm

    # --- Manual QA: retrieve + call LLM directly ---
    def run_query_manual(self, llm, question: str, top_k: int = 4) -> Tuple[str, List[Document]]:
        # Retrieve top_k documents
        retrieved: List[Document] = []
        try:
            retriever = self.vector_store.as_retriever(k=top_k)
            retrieved = retriever.get_relevant_documents(question)
        except Exception:
            if self.embeddings is None:
                raise RuntimeError("Embeddings not initialized. Call setup_vector_store first.")
            q_emb = self.embeddings.embed_query(question)
            qv = np.array(q_emb, dtype=np.float32)
            qv = qv / (np.linalg.norm(qv) or 1.0)
            sims = self.vector_store.normed.dot(qv)
            idxs = np.argsort(-sims)[:top_k]
            for i in idxs:
                d = self.vector_store.documents[i]
                md = dict(getattr(d, "metadata", {}) or {})
                md["_score"] = float(sims[i])
                retrieved.append(Document(page_content=d.page_content, metadata=md))

        # Build context string (truncate long chunks)
        ctx_pieces = []
        for d in retrieved:
            source = d.metadata.get("source", "unknown")
            snippet = (d.page_content or "").strip()
            if len(snippet) > 800:
                snippet = snippet[:800].rsplit(" ", 1)[0] + " …"
            ctx_pieces.append(f"Source: {source}\n{snippet}")
        context = "\n\n---\n\n".join(ctx_pieces) if ctx_pieces else "No relevant context found."

        # Build prompt
        prompt = (
            "You are a helpful assistant. Use the provided context to answer the question. "
            "If the answer is not present in the context, say you don't know.\n\n"
            f"CONTEXT:\n{context}\n\nQUESTION: {question}\n\nAnswer concisely:"
        )

        # Call the LLM directly
        try:
            answer = llm(prompt)
        except Exception:
            try:
                out = llm.generate([prompt])
                # extract text from generation result (may vary by wrapper)
                answer = out.generations[0][0].text
            except Exception as e:
                raise RuntimeError("LLM call failed. Inspect LLM wrapper/installation.") from e

        return answer, retrieved

# ---------------- Demo when run directly ----------------
if __name__ == "__main__":
    rag = RAGSystem(embedding_device=None)  # None -> auto-detect GPU if available
    docs = rag.load_docs("corpus")
    chunks = rag.create_chunks(docs, chunk_size=800, chunk_overlap=100)
    vs = rag.setup_vector_store(chunks)

    # Manual chain + run
    try:
        llm = rag.create_qa_chain_manual("mistral")
    except Exception as e:
        logger.error("Could not initialize Ollama LLM: %s", e)
        llm = None

    if llm:
        q = "What is the Dhamma according to Document 2?"
        ans, ctxs = rag.run_query_manual(llm, q, top_k=4)
        print("Answer:\n", ans)
        print("\nRetrieved contexts metadata:")
        for c in ctxs:
            print(c.metadata)
    else:
        print("LLM not available — vector store ready. You can still inspect retrieval results manually.")

