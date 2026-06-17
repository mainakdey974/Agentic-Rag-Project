"""
agentic_rag_single.py

Single-file Agentic RAG pipeline using:
- vLLM OpenAI-compatible endpoint
- BM25 retrieval
- Vector retrieval
- Graph expansion
- Optional FAISS
- Optional LangGraph
- Gradio UI for Jupyter/containerized environments without Docker access
- Attractive login page before main UI
- Evaluation + query logs

Platform:
- NexAgent Intelligence Platform

Usage:

1. Setup folders/config:
   python agentic_rag_single.py setup

2. Put documents into:
   agentic_rag_vllm_rocm/data/raw

3. Ingest + chunk:
   python agentic_rag_single.py ingest

4. Build indexes:
   python agentic_rag_single.py index

5. Ask:
   python agentic_rag_single.py ask "What is GNU used for?"

6. Launch UI:
   python agentic_rag_single.py ui

   If the container/Jupyter port is not exposed:
   python agentic_rag_single.py ui --share

7. Eval:
   python agentic_rag_single.py eval

8. Logs:
   python agentic_rag_single.py logs

9. Run setup + ingest + index:
   python agentic_rag_single.py pipeline
"""

from pathlib import Path
from typing import TypedDict
import os
import re
import json
import time
import pickle
import hashlib
import datetime
import logging
import argparse

import numpy as np
import pandas as pd


# =============================================================================
# Platform
# =============================================================================

PLATFORM_NAME = "NexAgent Intelligence Platform"
PLATFORM_TAGLINE = (
    "Agentic RAG workspace with hybrid retrieval, graph expansion, "
    "grounded citations, observability, evaluation, and secure access."
)


# =============================================================================
# Paths + Config
# =============================================================================

PROJECT_ROOT = Path(
    os.getenv("AGENTIC_RAG_PROJECT_ROOT", "agentic_rag_vllm_rocm")
).resolve()

RAW_DIR = PROJECT_ROOT / "data" / "raw"
DOCS_DIR = PROJECT_ROOT / "data" / "normalised"
CHUNKS_DIR = PROJECT_ROOT / "data" / "chunks"

INDEX_DIR = PROJECT_ROOT / "indexes"
BM25_DIR = INDEX_DIR / "bm25"
VECTOR_DIR = INDEX_DIR / "vector"
GRAPH_DIR = INDEX_DIR / "graph"

LOG_DIR = PROJECT_ROOT / "logs"
CACHE_DIR = PROJECT_ROOT / "cache"
CONFIG_DIR = PROJECT_ROOT / "configs"
REPORT_DIR = PROJECT_ROOT / "reports"

ALL_DIRS = [
    RAW_DIR,
    DOCS_DIR,
    CHUNKS_DIR,
    INDEX_DIR,
    BM25_DIR,
    VECTOR_DIR,
    GRAPH_DIR,
    LOG_DIR,
    CACHE_DIR,
    CONFIG_DIR,
    REPORT_DIR,
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    force=True,
)

logger = logging.getLogger("agentic_rag")


DEFAULT_CONFIG = {
    "platform_name": PLATFORM_NAME,
    "corpus_version": "v0.1",
    "supported_extensions": [
        ".txt",
        ".md",
        ".csv",
        ".json",
        ".html",
        ".htm",
        ".pdf",
        ".docx",
    ],
    "chunk_size_words": 450,
    "chunk_overlap_words": 90,
    "min_chunk_words": 40,
    "bm25_top_k": 100,
    "vector_top_k": 100,
    "graph_top_k": 50,
    "final_context_k": 8,
    "hybrid_weights": {
        "bm25": 0.40,
        "vector": 0.45,
        "graph": 0.15,
    },
    "confidence_thresholds": {
        "high": 0.30,
        "medium": 0.20,
        "low": 0.10,
    },

    # Small cuda-friendly embedding model.
    # Replace with BAAI/bge-small-en-v1.5 if you want slightly better quality.
    "local_embedding_model": os.getenv(
        "LOCAL_EMBEDDING_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2",
    ),
    "embedding_device": os.getenv("EMBEDDING_DEVICE", "cuda"),
    "embedding_batch_size": int(os.getenv("EMBEDDING_BATCH_SIZE", "16")),

    "vllm": {
        "base_url": os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1"),
        "api_key": os.getenv("VLLM_API_KEY", "EMPTY"),
        "chat_model": os.getenv("VLLM_CHAT_MODEL", "Qwen/Qwen2.5-7B-Instruct"),
        "temperature": 0.0,
        "max_tokens": 700,
    },

    # UI access is checked from environment variables:
    # NEXAGENT_USERNAME and NEXAGENT_PASSWORD.
    # Defaults are admin/admin123 for local demo only.
    "auth": {
        "enabled": True,
        "username_env": "NEXAGENT_USERNAME",
        "password_env": "NEXAGENT_PASSWORD",
    },

    "fallback": (
        "I could not find enough evidence in the available documents "
        "to answer this reliably."
    ),
}


# =============================================================================
# Common Helpers
# =============================================================================

def ensure_dirs():
    for d in ALL_DIRS:
        d.mkdir(parents=True, exist_ok=True)


def config_path():
    return CONFIG_DIR / "rag_config.json"


def save_config(config=None):
    ensure_dirs()
    config = config or DEFAULT_CONFIG

    with open(config_path(), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    return config_path()


def load_config(create_if_missing=True):
    ensure_dirs()

    if not config_path().exists():
        if create_if_missing:
            save_config(DEFAULT_CONFIG)
        else:
            raise FileNotFoundError(config_path())

    with open(config_path(), "r", encoding="utf-8") as f:
        return json.load(f)


def now_utc_iso():
    return datetime.datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def sha256_text(text):
    return hashlib.sha256(
        str(text or "").encode("utf-8", errors="ignore")
    ).hexdigest()


def sha256_file(path, block_size=1024 * 1024):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            b = f.read(block_size)
            if not b:
                break
            h.update(b)

    return h.hexdigest()


def doc_id_for(path, checksum):
    return "doc_" + sha256_text(f"{path}::{checksum}")[:20]


def chunk_id_for(doc_id, i):
    return f"{doc_id}_chunk_{i:06d}"


def clean_text(text):
    text = str(text or "").replace("\x00", " ")
    text = re.sub(r"\r\n|\r", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def strip_html(text):
    text = re.sub(r"(?is)<script.*?>.*?</script>", " ", str(text or ""))
    text = re.sub(r"(?is)<style.*?>.*?</style>", " ", text)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    text = text.replace("&nbsp;", " ").replace("&amp;", "&")
    return clean_text(text)


def read_text_file(path):
    for enc in ["utf-8", "utf-8-sig", "cp1252", "latin-1"]:
        try:
            return Path(path).read_text(encoding=enc, errors="ignore")
        except Exception:
            pass

    return ""


def tokenize(text):
    return re.findall(r"[a-zA-Z0-9_]+", str(text or "").lower())


def save_df(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        df.to_parquet(path, index=False)
        return path
    except Exception:
        csv_path = path.with_suffix(".csv")
        df.to_csv(csv_path, index=False)
        return csv_path


def load_df(path):
    path = Path(path)

    if path.exists():
        if path.suffix == ".parquet":
            return pd.read_parquet(path)

        return pd.read_csv(path)

    csv_path = path.with_suffix(".csv")

    if csv_path.exists():
        return pd.read_csv(csv_path)

    raise FileNotFoundError(path)


def write_jsonl(path, rec):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")


# =============================================================================
# Login / Access Helpers
# =============================================================================

def get_login_username():
    return os.getenv("NEXAGENT_USERNAME", "admin")


def get_login_password():
    return os.getenv("NEXAGENT_PASSWORD", "Password1234")


def validate_login(username, password):
    """
    Simple environment-based login validation.

    For local/demo use:
      export NEXAGENT_USERNAME=admin
      export NEXAGENT_PASSWORD='your-strong-password'

    Default credentials:
      admin / Password1234

    In production, always set NEXAGENT_USERNAME and NEXAGENT_PASSWORD.
    """
    expected_username = get_login_username()
    expected_password = get_login_password()

    return (
        str(username or "").strip() == expected_username
        and str(password or "") == expected_password
    )


def login_message(success=False, error=""):
    if success:
        return (
            "### Access granted\n\n"
            f"Welcome to **{PLATFORM_NAME}**."
        )

    if error:
        return f"### Access denied\n\n{error}"

    return ""


# =============================================================================
# 00 Setup
# =============================================================================

def command_setup():
    import importlib.util

    cfg_path = save_config()

    print("PROJECT_ROOT =", PROJECT_ROOT)
    print("Put raw docs in =", RAW_DIR)
    print("Config saved =", cfg_path)
    print("Platform =", PLATFORM_NAME)

    packages = [
        "langchain",
        "langchain_openai",
        "langgraph",
        "sentence_transformers",
        "faiss",
        "rank_bm25",
        "networkx",
        "matplotlib",
        "openai",
        "pandas",
        "numpy",
        "gradio",
        "pypdf",
        "docx",
    ]

    print("\nPackage availability:")

    for pkg in packages:
        ok = importlib.util.find_spec(pkg) is not None
        print(f"  {pkg}: {'OK' if ok else 'MISSING'}")


# =============================================================================
# 01 Ingest + Chunk
# =============================================================================

def extract_file(path: Path) -> str:
    ext = path.suffix.lower()

    if ext in [".txt", ".md"]:
        return clean_text(read_text_file(path))

    if ext in [".html", ".htm"]:
        return strip_html(read_text_file(path))

    if ext == ".csv":
        try:
            df = pd.read_csv(path)
            rows = df.astype(str).fillna("").agg(" | ".join, axis=1).tolist()
            return clean_text("\n".join(rows))
        except Exception:
            return clean_text(read_text_file(path))

    if ext == ".json":
        try:
            obj = json.loads(read_text_file(path))
            return clean_text(json.dumps(obj, ensure_ascii=False, indent=2))
        except Exception:
            return clean_text(read_text_file(path))

    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except Exception:
            from PyPDF2 import PdfReader

        reader = PdfReader(str(path))
        pages = []

        for i, page in enumerate(reader.pages):
            pages.append(f"\n[PAGE {i + 1}]\n" + (page.extract_text() or ""))

        return clean_text("\n".join(pages))

    if ext == ".docx":
        from docx import Document

        d = Document(str(path))
        return clean_text("\n".join(p.text for p in d.paragraphs))

    return ""


def quality(text):
    if not text:
        return 0.0

    chars = len(text)
    words = len(tokenize(text))
    useful = sum(c.isalnum() or c.isspace() for c in text) / max(chars, 1)

    return round(min(1.0, 0.7 * useful + 0.3 * min(words / 100, 1)), 4)


def chunk_words(words, size, overlap):
    step = max(1, size - overlap)

    for start in range(0, len(words), step):
        end = min(len(words), start + size)

        yield start, end, words[start:end]

        if end >= len(words):
            break


def ingest_documents(config):
    supported = set(config["supported_extensions"])
    records = []

    for path in RAW_DIR.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in supported:
            continue

        try:
            checksum = sha256_file(path)
            doc_id = doc_id_for(path, checksum)
            text = extract_file(path)

            records.append(
                {
                    "doc_id": doc_id,
                    "source_path": str(path),
                    "file_name": path.name,
                    "extension": path.suffix.lower(),
                    "checksum": checksum,
                    "modified_time": datetime.datetime.fromtimestamp(
                        path.stat().st_mtime
                    ).isoformat(),
                    "clean_text": text,
                    "word_count": len(tokenize(text)),
                    "quality": quality(text),
                    "status": "ok" if text else "empty",
                }
            )

        except Exception as e:
            records.append(
                {
                    "doc_id": None,
                    "source_path": str(path),
                    "file_name": path.name,
                    "extension": path.suffix.lower(),
                    "status": "failed",
                    "error": repr(e),
                }
            )

    docs_df = pd.DataFrame(records)
    saved = save_df(docs_df, DOCS_DIR / "documents.parquet")

    print("documents:", len(docs_df), "saved:", saved)

    if len(docs_df):
        print(docs_df.head().to_string())

    return docs_df


def create_chunks(docs_df, config):
    chunks = []

    if docs_df.empty or "status" not in docs_df.columns:
        chunks_df = pd.DataFrame(chunks)
        saved = save_df(chunks_df, CHUNKS_DIR / "chunks.parquet")
        print("chunks:", len(chunks_df), "saved:", saved)
        return chunks_df

    for _, row in docs_df[docs_df["status"].eq("ok")].iterrows():
        words = str(row["clean_text"]).split()

        for i, (s, e, w) in enumerate(
            chunk_words(
                words,
                config["chunk_size_words"],
                config["chunk_overlap_words"],
            )
        ):
            if len(w) < config["min_chunk_words"]:
                continue

            chunks.append(
                {
                    "chunk_id": chunk_id_for(row["doc_id"], i),
                    "doc_id": row["doc_id"],
                    "chunk_index": i,
                    "chunk_text": " ".join(w),
                    "source_path": row["source_path"],
                    "file_name": row["file_name"],
                    "start_word": s,
                    "end_word": e,
                    "word_count": len(w),
                    "quality": row["quality"],
                }
            )

    chunks_df = pd.DataFrame(chunks)
    saved = save_df(chunks_df, CHUNKS_DIR / "chunks.parquet")

    print("chunks:", len(chunks_df), "saved:", saved)

    if len(chunks_df):
        print(chunks_df.head().to_string())

    return chunks_df


def command_ingest():
    config = load_config()
    docs_df = ingest_documents(config)
    create_chunks(docs_df, config)


# =============================================================================
# 02 Build Indexes
# =============================================================================

def build_bm25(texts, chunk_ids):
    try:
        from rank_bm25 import BM25Okapi

        tokenized = [tokenize(t) for t in texts]
        bm25 = BM25Okapi(tokenized)

        payload = {
            "type": "rank_bm25",
            "tokenized": tokenized,
            "chunk_ids": chunk_ids,
            "bm25": bm25,
        }

    except Exception as e:
        print("rank_bm25 unavailable; using fallback token overlap scoring:", repr(e))

        tokenized = [tokenize(t) for t in texts]

        payload = {
            "type": "fallback",
            "tokenized": tokenized,
            "chunk_ids": chunk_ids,
        }

    with open(BM25_DIR / "bm25.pkl", "wb") as f:
        pickle.dump(payload, f)

    print("BM25 saved:", BM25_DIR / "bm25.pkl")


def build_vectors(texts, config):
    """
    Build local SentenceTransformer vectors.
    """

    if not texts:
        raise RuntimeError("No texts found for vector indexing.")

    embed_meta = {
        "backend": None,
        "model": None,
        "device": None,
    }

    try:
        from sentence_transformers import SentenceTransformer

        model_name = config.get(
            "local_embedding_model",
            "sentence-transformers/all-MiniLM-L6-v2",
        )

        batch_size = int(config.get("embedding_batch_size", 16))

        device = config.get(
            "embedding_device",
            os.getenv("EMBEDDING_DEVICE", "cuda"),
        )

        print("=" * 80)
        print("Embedding configuration")
        print("=" * 80)
        print(f"Model       : {model_name}")
        print(f"Device      : {device}")
        print(f"Batch size  : {batch_size}")
        print(f"Text count  : {len(texts)}")
        print("=" * 80)

        print("Loading SentenceTransformer model...")
        st = SentenceTransformer(
            model_name,
            device=device,
        )
        print("Model loaded successfully.")

        print("Starting embedding generation...")
        vectors = st.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32")
        print("Embedding generation completed.")

        embed_meta = {
            "backend": "sentence_transformers",
            "model": model_name,
            "device": device,
        }

    except KeyboardInterrupt:
        print("\nEmbedding interrupted by user.")
        raise

    except Exception as e:
        print("SentenceTransformer embeddings failed:", repr(e))
        raise

    vectors = vectors / (
        np.linalg.norm(
            vectors,
            axis=1,
            keepdims=True,
        ) + 1e-12
    )

    np.save(
        VECTOR_DIR / "vectors.npy",
        vectors,
    )

    with open(
        VECTOR_DIR / "vector_meta.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            {
                **embed_meta,
                "dim": int(vectors.shape[1]),
                "count": int(vectors.shape[0]),
            },
            f,
            indent=2,
        )

    print("vectors:", vectors.shape, embed_meta)

    return vectors


def build_faiss(vectors, chunk_ids):
    try:
        import faiss

        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)

        faiss.write_index(index, str(VECTOR_DIR / "faiss.index"))

        print("FAISS index saved:", VECTOR_DIR / "faiss.index")

    except Exception as e:
        print("FAISS skipped; numpy search will be used:", repr(e))

    with open(VECTOR_DIR / "chunk_ids.pkl", "wb") as f:
        pickle.dump(chunk_ids, f)


def build_graph(chunks_df):
    edges = []

    if chunks_df.empty:
        edges_df = pd.DataFrame(columns=["src", "dst", "edge_type"])
        saved = save_df(edges_df, GRAPH_DIR / "graph_edges.parquet")
        print("graph edges:", len(edges_df), "saved:", saved)
        return

    for doc_id, g in chunks_df.sort_values(["doc_id", "chunk_index"]).groupby("doc_id"):
        ids = g["chunk_id"].tolist()

        for a, b in zip(ids, ids[1:]):
            edges.append(
                {
                    "src": a,
                    "dst": b,
                    "edge_type": "next_chunk",
                }
            )
            edges.append(
                {
                    "src": b,
                    "dst": a,
                    "edge_type": "prev_chunk",
                }
            )

    edges_df = pd.DataFrame(edges, columns=["src", "dst", "edge_type"])
    saved = save_df(edges_df, GRAPH_DIR / "graph_edges.parquet")

    print("graph edges:", len(edges_df), "saved:", saved)


def command_index(
    embedding_model=None,
    embedding_device=None,
    embedding_batch_size=None,
):
    config = load_config()

    if embedding_model:
        config["local_embedding_model"] = embedding_model

    if embedding_device:
        config["embedding_device"] = embedding_device

    if embedding_batch_size:
        config["embedding_batch_size"] = int(embedding_batch_size)

    chunks_df = load_df(CHUNKS_DIR / "chunks.parquet")

    if chunks_df.empty:
        raise RuntimeError(
            "No chunks found. Run ingest first and ensure raw documents exist."
        )

    texts = chunks_df["chunk_text"].astype(str).tolist()
    chunk_ids = chunks_df["chunk_id"].astype(str).tolist()

    print("chunks loaded:", len(chunks_df))

    build_bm25(texts, chunk_ids)
    vectors = build_vectors(texts, config)
    build_faiss(vectors, chunk_ids)
    build_graph(chunks_df)


# =============================================================================
# 03 Runtime Agentic RAG
# =============================================================================

class RAGRuntime:
    def __init__(self):
        self.config = load_config()

        self.chunks_df = load_df(CHUNKS_DIR / "chunks.parquet")
        self.edges_df = load_df(GRAPH_DIR / "graph_edges.parquet")

        self.chunk_by_id = self.chunks_df.set_index("chunk_id").to_dict("index")

        self.texts = self.chunks_df["chunk_text"].astype(str).tolist()
        self.chunk_ids = self.chunks_df["chunk_id"].astype(str).tolist()

        with open(BM25_DIR / "bm25.pkl", "rb") as f:
            self.bm25_payload = pickle.load(f)

        self.vectors = np.load(VECTOR_DIR / "vectors.npy")

        with open(VECTOR_DIR / "vector_meta.json", "r", encoding="utf-8") as f:
            self.vector_meta = json.load(f)

        try:
            with open(VECTOR_DIR / "chunk_ids.pkl", "rb") as f:
                self.vector_chunk_ids = pickle.load(f)
        except Exception:
            self.vector_chunk_ids = self.chunk_ids

        self.embedding_model = None

        self.system_prompt = """You are a strict citation-grounded RAG assistant.
Use only the supplied context. Every factual claim must cite chunk_id in square brackets.
If context is insufficient, say you cannot answer from available documents.
Do not use prior knowledge."""

        self.rag_app = self._build_langgraph_if_available()

        print("RAG runtime ready:", len(self.chunks_df), self.vector_meta)

    def bm25_search(self, query, k=None):
        k = k or self.config["bm25_top_k"]
        q = tokenize(query)

        if self.bm25_payload["type"] == "rank_bm25":
            scores = self.bm25_payload["bm25"].get_scores(q)
        else:
            qset = set(q)
            scores = np.array(
                [
                    len(qset.intersection(set(toks))) / max(len(qset), 1)
                    for toks in self.bm25_payload["tokenized"]
                ]
            )

        idx = np.argsort(scores)[::-1][:k]

        maxs = (
            float(scores[idx[0]])
            if len(idx) and scores[idx[0]] != 0
            else 1.0
        )

        return [
            {
                "chunk_id": self.chunk_ids[i],
                "bm25_score": float(scores[i] / maxs),
            }
            for i in idx
            if scores[i] > 0
        ]

    def embed_query(self, query):
        """
        Embed query using the same model used during indexing.
        """

        if self.vector_meta["backend"] == "vllm_openai":
            from openai import OpenAI

            client = OpenAI(
                base_url=self.config["vllm"]["base_url"],
                api_key=self.config["vllm"]["api_key"],
            )

            resp = client.embeddings.create(
                model=self.vector_meta["model"],
                input=[query],
            )

            v = np.array(resp.data[0].embedding, dtype="float32")

        else:
            from sentence_transformers import SentenceTransformer

            device = self.vector_meta.get(
                "device",
                os.getenv(
                    "EMBEDDING_DEVICE",
                    self.config.get("embedding_device", "cuda"),
                ),
            )

            if self.embedding_model is None:
                print(f"Loading query embedding model: {self.vector_meta['model']}")
                print(f"Device: {device}")

                self.embedding_model = SentenceTransformer(
                    self.vector_meta["model"],
                    device=device,
                )

                print("Query embedding model loaded.")

            v = self.embedding_model.encode(
                [query],
                normalize_embeddings=True,
                convert_to_numpy=True,
            ).astype("float32")[0]

        return v / (np.linalg.norm(v) + 1e-12)

    def vector_search(self, query, k=None):
        k = k or self.config["vector_top_k"]

        qv = self.embed_query(query).astype("float32")

        try:
            import faiss

            index_path = VECTOR_DIR / "faiss.index"

            if not index_path.exists():
                raise FileNotFoundError(index_path)

            index = faiss.read_index(str(index_path))
            scores, idx = index.search(qv.reshape(1, -1), k)

            return [
                {
                    "chunk_id": self.vector_chunk_ids[int(i)],
                    "vector_score": float(s),
                }
                for s, i in zip(scores[0], idx[0])
                if i >= 0
            ]

        except Exception:
            scores = self.vectors @ qv
            idx = np.argsort(scores)[::-1][:k]

            return [
                {
                    "chunk_id": self.vector_chunk_ids[i],
                    "vector_score": float(scores[i]),
                }
                for i in idx
            ]

    def graph_expand(self, seed_ids, k=None):
        k = k or self.config["graph_top_k"]
        seed = set(seed_ids)

        if self.edges_df.empty:
            return []

        sub = self.edges_df[self.edges_df["src"].isin(seed)]

        out = []

        if len(sub):
            for cid, cnt in sub["dst"].value_counts().head(k).items():
                if cid not in seed:
                    out.append(
                        {
                            "chunk_id": cid,
                            "graph_score": min(1.0, float(cnt) / 2.0),
                        }
                    )

        return out

    def merge_candidates(self, bm25, vec, graph):
        weights = self.config["hybrid_weights"]
        merged = {}

        for row in bm25:
            merged.setdefault(
                row["chunk_id"],
                {
                    "chunk_id": row["chunk_id"],
                    "bm25_score": 0,
                    "vector_score": 0,
                    "graph_score": 0,
                },
            )
            merged[row["chunk_id"]]["bm25_score"] = row["bm25_score"]

        for row in vec:
            merged.setdefault(
                row["chunk_id"],
                {
                    "chunk_id": row["chunk_id"],
                    "bm25_score": 0,
                    "vector_score": 0,
                    "graph_score": 0,
                },
            )
            merged[row["chunk_id"]]["vector_score"] = row["vector_score"]

        for row in graph:
            merged.setdefault(
                row["chunk_id"],
                {
                    "chunk_id": row["chunk_id"],
                    "bm25_score": 0,
                    "vector_score": 0,
                    "graph_score": 0,
                },
            )
            merged[row["chunk_id"]]["graph_score"] = row["graph_score"]

        rows = list(merged.values())

        for r in rows:
            r["hybrid_score"] = (
                weights["bm25"] * r["bm25_score"]
                + weights["vector"] * r["vector_score"]
                + weights["graph"] * r["graph_score"]
            )

            meta = self.chunk_by_id.get(r["chunk_id"], {})

            r["text"] = meta.get("chunk_text", "")
            r["source_path"] = meta.get("source_path", "")
            r["file_name"] = meta.get("file_name", "")

        return sorted(rows, key=lambda x: x["hybrid_score"], reverse=True)

    def retrieve(self, question):
        b = self.bm25_search(question)
        v = self.vector_search(question)

        seeds = [x["chunk_id"] for x in (b[:25] + v[:25])]
        g = self.graph_expand(seeds)

        return self.merge_candidates(b, v, g)[: self.config["final_context_k"]]

    def confidence(self, ctx):
        if not ctx:
            return 0.0

        top = np.mean(
            [
                c["hybrid_score"]
                for c in ctx[: min(5, len(ctx))]
            ]
        )

        diversity = len(set(c["source_path"] for c in ctx)) / max(len(ctx), 1)

        return round(float(min(1.0, 0.85 * top + 0.15 * diversity)), 4)

    def format_context(self, ctx):
        parts = []

        for i, c in enumerate(ctx, 1):
            parts.append(
                f"[SOURCE {i}] "
                f"chunk_id={c['chunk_id']} "
                f"file={c['file_name']} "
                f"score={c['hybrid_score']:.3f}\n"
                f"{c['text']}"
            )

        return "\n\n".join(parts)

    def generate_answer(self, question, ctx):
        prompt = (
            f"{self.system_prompt}\n\n"
            f"CONTEXT:\n{self.format_context(ctx)}\n\n"
            f"QUESTION:\n{question}\n\n"
            f"ANSWER:"
        )

        try:
            from langchain_openai import ChatOpenAI

            llm = ChatOpenAI(
                base_url=self.config["vllm"]["base_url"],
                api_key=self.config["vllm"]["api_key"],
                model=self.config["vllm"]["chat_model"],
                temperature=self.config["vllm"]["temperature"],
                max_tokens=self.config["vllm"]["max_tokens"],
            )

            return llm.invoke(prompt).content

        except Exception:
            from openai import OpenAI

            client = OpenAI(
                base_url=self.config["vllm"]["base_url"],
                api_key=self.config["vllm"]["api_key"],
            )

            resp = client.chat.completions.create(
                model=self.config["vllm"]["chat_model"],
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
                temperature=self.config["vllm"]["temperature"],
                max_tokens=self.config["vllm"]["max_tokens"],
            )

            return resp.choices[0].message.content

    def verify_citations(self, answer, ctx):
        allowed = {c["chunk_id"] for c in ctx}

        cited = set(
            re.findall(
                r"doc_[a-f0-9]{20}_chunk_\d{6}",
                answer or "",
            )
        )

        invalid = cited - allowed

        return {
            "ok": len(invalid) == 0,
            "cited": sorted(cited),
            "allowed": sorted(allowed),
            "invalid": sorted(invalid),
        }

    def _build_langgraph_if_available(self):
        try:
            from langgraph.graph import StateGraph, START, END

            runtime = self

            class RAGState(TypedDict):
                question: str
                context: list
                confidence: float
                answer: str
                citation_check: dict
                final_answer: str

            def n_retrieve(state):
                ctx = runtime.retrieve(state["question"])

                return {
                    "context": ctx,
                    "confidence": runtime.confidence(ctx),
                }

            def route_after_retrieve(state):
                if (
                    state["confidence"]
                    >= runtime.config["confidence_thresholds"]["medium"]
                ):
                    return "generate"

                return "fallback"

            def n_generate(state):
                ans = runtime.generate_answer(
                    state["question"],
                    state["context"],
                )

                return {
                    "answer": ans,
                    "citation_check": runtime.verify_citations(
                        ans,
                        state["context"],
                    ),
                }

            def route_after_generate(state):
                if state["citation_check"].get("ok"):
                    return "final"

                return "fallback"

            def n_final(state):
                return {
                    "final_answer": state["answer"],
                }

            def n_fallback(state):
                return {
                    "final_answer": runtime.config["fallback"],
                }

            graph = StateGraph(RAGState)

            graph.add_node("retrieve", n_retrieve)
            graph.add_node("generate", n_generate)
            graph.add_node("final", n_final)
            graph.add_node("fallback", n_fallback)

            graph.add_edge(START, "retrieve")

            graph.add_conditional_edges(
                "retrieve",
                route_after_retrieve,
                {
                    "generate": "generate",
                    "fallback": "fallback",
                },
            )

            graph.add_conditional_edges(
                "generate",
                route_after_generate,
                {
                    "final": "final",
                    "fallback": "fallback",
                },
            )

            graph.add_edge("final", END)
            graph.add_edge("fallback", END)

            return graph.compile()

        except Exception as e:
            print("LangGraph unavailable, using sequential fallback:", repr(e))
            return None

    def ask_state(self, question):
        qid = "query_" + sha256_text(str(time.time()) + question)[:16]

        if self.rag_app:
            state = self.rag_app.invoke(
                {
                    "question": question,
                }
            )

        else:
            ctx = self.retrieve(question)
            conf = self.confidence(ctx)

            if conf < self.config["confidence_thresholds"]["medium"]:
                state = {
                    "question": question,
                    "context": ctx,
                    "confidence": conf,
                    "final_answer": self.config["fallback"],
                }

            else:
                ans = self.generate_answer(question, ctx)
                chk = self.verify_citations(ans, ctx)

                state = {
                    "question": question,
                    "context": ctx,
                    "confidence": conf,
                    "answer": ans,
                    "citation_check": chk,
                    "final_answer": ans if chk["ok"] else self.config["fallback"],
                }

        write_jsonl(
            LOG_DIR / "query_logs.jsonl",
            {
                "query_id": qid,
                "ts": now_utc_iso(),
                **state,
            },
        )

        return qid, state

    def ask(self, question):
        _, state = self.ask_state(question)
        return state["final_answer"]


def command_ask(question):
    runtime = RAGRuntime()
    answer = runtime.ask(question)
    print(answer)


# =============================================================================
# 04 Eval + Observability
# =============================================================================

def ensure_eval_file():
    eval_path = PROJECT_ROOT / "eval_questions.csv"

    if not eval_path.exists():
        pd.DataFrame(
            [
                {
                    "question": "sample answerable question",
                    "expected_chunk_id": "",
                    "answerable": True,
                },
                {
                    "question": "sample unanswerable question",
                    "expected_chunk_id": "",
                    "answerable": False,
                },
            ]
        ).to_csv(eval_path, index=False)

    print("Edit eval file:", eval_path)

    return eval_path


def command_eval():
    config = load_config()
    eval_path = ensure_eval_file()

    runtime = RAGRuntime()

    eval_df = pd.read_csv(eval_path)

    results = []

    for _, row in eval_df.iterrows():
        q = row["question"]

        try:
            ctx = runtime.retrieve(q)
            ans = runtime.ask(q)

            expected = str(row.get("expected_chunk_id", "") or "")

            got_expected = bool(expected) and expected in [
                c.get("chunk_id") for c in ctx
            ]

            fallback = config["fallback"] in ans

            results.append(
                {
                    "question": q,
                    "answer": ans,
                    "got_expected_chunk": got_expected,
                    "fallback": fallback,
                    "retrieved_chunk_ids": ",".join(
                        [c.get("chunk_id", "") for c in ctx]
                    ),
                }
            )

        except Exception as e:
            results.append(
                {
                    "question": q,
                    "answer": "ERROR",
                    "error": repr(e),
                }
            )

    res_df = pd.DataFrame(results)
    saved = save_df(res_df, REPORT_DIR / "eval_results.parquet")

    print("eval results saved:", saved)
    print(res_df.to_string())


def command_logs():
    log_path = LOG_DIR / "query_logs.jsonl"

    rows = []

    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))

    logs_df = pd.DataFrame(rows)

    print("queries logged:", len(logs_df))

    if len(logs_df):
        print(logs_df.tail().to_string())


# =============================================================================
# 05 Gradio UI
# ============================================================================= 

def get_login_password():
    return os.getenv("NEXAGENT_PASSWORD", "admin123")


def command_ui(host="0.0.0.0", port=7860, share=False, inline=False):
    """
    Production-grade Gradio UI for Agentic RAG.

    UI-only replacement.
    Backend/indexing/retrieval code remains unchanged.
    """

    try:
        import gradio as gr
    except Exception as e:
        raise RuntimeError(
            "Gradio is not installed. Install it with:\n\n"
            "  pip install gradio\n\n"
            f"Original error: {repr(e)}"
        )

    import shutil
    import traceback
    import html as html_lib

    runtime_holder = {
        "runtime": None,
        "load_error": None,
        "last_context": [],
        "last_question": "",
        "last_query_id": "",
    }

    css = """
    .gradio-container {
        max-width: 1500px !important;
        margin: auto !important;
    }

    .nex-login-shell {
        min-height: 86vh;
        display: flex;
        align-items: center;
        justify-content: center;
        padding: 36px;
        border-radius: 30px;
        overflow: hidden;
        position: relative;
        background:
            radial-gradient(circle at 15% 10%, rgba(59,130,246,0.35), transparent 28%),
            radial-gradient(circle at 85% 80%, rgba(168,85,247,0.34), transparent 32%),
            linear-gradient(135deg, #020617 0%, #0f172a 45%, #111827 100%);
    }

    .nex-login-shell::before {
        content: "";
        position: absolute;
        width: 520px;
        height: 520px;
        top: -180px;
        right: -140px;
        border-radius: 999px;
        background: radial-gradient(circle, rgba(37,99,235,0.42), transparent 62%);
        filter: blur(10px);
    }

    .nex-login-shell::after {
        content: "";
        position: absolute;
        width: 480px;
        height: 480px;
        bottom: -170px;
        left: -130px;
        border-radius: 999px;
        background: radial-gradient(circle, rgba(124,58,237,0.36), transparent 62%);
        filter: blur(12px);
    }

    .nex-login-card {
        position: relative;
        z-index: 2;
        width: min(1080px, 100%);
        display: grid !important;
        grid-template-columns: 1.15fr 0.85fr;
        gap: 0 !important;
        border-radius: 32px;
        overflow: hidden;
        background: rgba(255,255,255,0.08);
        border: 1px solid rgba(255,255,255,0.20);
        box-shadow: 0 36px 100px rgba(0,0,0,0.48);
        backdrop-filter: blur(22px);
    }

    .nex-login-brand {
        padding: 54px 50px !important;
        background:
            linear-gradient(145deg, rgba(37,99,235,0.34), rgba(124,58,237,0.22)),
            rgba(15,23,42,0.48);
        color: #ffffff !important;
    }

    .nex-login-brand h1 {
        color: #ffffff !important;
        font-size: 42px;
        line-height: 1.02;
        letter-spacing: -0.05em;
        margin: 0 0 16px 0;
        font-weight: 950;
    }

    .nex-login-brand p {
        color: rgba(255,255,255,0.88) !important;
        font-size: 14px;
        line-height: 1.65;
        margin: 0 0 26px 0;
        max-width: 620px;
    }

    .nex-login-logo {
        width: 54px;
        height: 54px;
        display: flex;
        align-items: center;
        justify-content: center;
        border-radius: 18px;
        margin-bottom: 22px;
        background: rgba(255,255,255,0.16);
        border: 1px solid rgba(255,255,255,0.24);
        box-shadow: inset 0 1px 0 rgba(255,255,255,0.22);
        font-size: 25px;
    }

    .nex-login-badge {
        display: inline-flex;
        padding: 7px 12px;
        border-radius: 999px;
        background: rgba(255,255,255,0.14);
        border: 1px solid rgba(255,255,255,0.26);
        color: #ffffff !important;
        font-size: 11px;
        font-weight: 850;
        margin: 7px 7px 0 0;
        letter-spacing: 0.01em;
    }

    .nex-login-panel {
        padding: 54px 48px !important;
        background: rgba(248,250,252,0.98);
        color: #0f172a !important;
    }

    .nex-login-panel h2 {
        margin: 0 0 8px 0;
        color: #0f172a !important;
        font-size: 28px;
        font-weight: 950;
        letter-spacing: -0.04em;
    }

    .nex-login-panel p {
        color: #64748b !important;
        font-size: 13px;
        margin: 0 0 22px 0;
        line-height: 1.55;
    }

    .nex-login-panel input {
        border-radius: 14px !important;
        border: 1px solid #cbd5e1 !important;
        background: #ffffff !important;
        min-height: 46px !important;
    }

    .nex-login-panel button {
        width: 100% !important;
        min-height: 46px !important;
        border-radius: 14px !important;
        font-weight: 850 !important;
        margin-top: 4px !important;
        box-shadow: 0 12px 30px rgba(37,99,235,0.22);
    }

    .nex-login-hint {
        margin-top: 16px;
        padding: 12px 14px;
        border-radius: 16px;
        background: #eff6ff;
        border: 1px solid #bfdbfe;
        color: #1e3a8a !important;
        font-size: 12px;
        font-weight: 700;
        line-height: 1.48;
    }

    .rag-hero {
        background: linear-gradient(135deg, #020617 0%, #1e40af 45%, #7c3aed 100%);
        padding: 18px 22px;
        border-radius: 18px;
        color: #ffffff !important;
        margin-bottom: 10px;
        box-shadow: 0 10px 28px rgba(37, 99, 235, 0.22);
    }

    .rag-hero h1,
    .rag-hero p,
    .rag-hero span,
    .rag-hero div {
        color: #ffffff !important;
    }

    .rag-hero h1 {
        font-size: 26px;
        font-weight: 950;
        margin: 0 0 4px 0;
        letter-spacing: -0.03em;
    }

    .rag-hero p {
        font-size: 13px;
        margin: 0;
        opacity: 0.92;
        line-height: 1.35;
    }

    .rag-badge {
        display: inline-block;
        padding: 4px 9px;
        border-radius: 999px;
        background: rgba(255,255,255,0.16);
        border: 1px solid rgba(255,255,255,0.28);
        margin-right: 6px;
        margin-top: 8px;
        font-size: 11px;
        font-weight: 750;
        color: #ffffff !important;
    }

    .rag-card {
        border: 1px solid rgba(37, 99, 235, 0.16);
        border-radius: 16px;
        background: #ffffff !important;
        color: #0f172a !important;
        overflow: hidden;
        box-shadow: 0 8px 22px rgba(15, 23, 42, 0.07);
    }

    .rag-card,
    .rag-card * {
        box-sizing: border-box;
    }

    .rag-card-header-blue {
        background: linear-gradient(135deg, #2563eb 0%, #7c3aed 100%);
        color: #ffffff !important;
        padding: 10px 13px;
    }

    .rag-card-header-green {
        background: linear-gradient(135deg, #059669 0%, #2563eb 100%);
        color: #ffffff !important;
        padding: 10px 13px;
    }

    .rag-card-header-blue h3,
    .rag-card-header-green h3 {
        margin: 0;
        color: #ffffff !important;
        font-size: 15px;
        font-weight: 900;
    }

    .rag-card-body {
        padding: 12px;
        background: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
    }

    .rag-metric-grid {
        display: grid;
        grid-template-columns: 1fr;
        gap: 7px;
    }

    .rag-metric {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
        padding: 7px 9px;
        border-radius: 11px;
        background: #f8fafc;
        border: 1px solid #e2e8f0;
    }

    .rag-metric-label {
        color: #475569 !important;
        font-size: 11px;
        font-weight: 800;
        min-width: 140px;
    }

    .rag-pill {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        padding: 3px 8px;
        border-radius: 999px;
        font-size: 10px;
        font-weight: 900;
        white-space: nowrap;
        letter-spacing: 0.02em;
    }

    .rag-pill-green {
        color: #065f46 !important;
        background: #d1fae5;
        border: 1px solid #6ee7b7;
    }

    .rag-pill-blue {
        color: #1e3a8a !important;
        background: #dbeafe;
        border: 1px solid #93c5fd;
    }

    .rag-pill-purple {
        color: #581c87 !important;
        background: #ede9fe;
        border: 1px solid #c4b5fd;
    }

    .rag-pill-amber {
        color: #92400e !important;
        background: #fef3c7;
        border: 1px solid #fcd34d;
    }

    .rag-pill-red {
        color: #991b1b !important;
        background: #fee2e2;
        border: 1px solid #fca5a5;
    }

    .rag-kpi-row {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 7px;
        margin: 8px 0;
    }

    .rag-kpi {
        border-radius: 12px;
        padding: 8px;
        background: linear-gradient(135deg, #eff6ff 0%, #f5f3ff 100%);
        border: 1px solid #bfdbfe;
    }

    .rag-kpi-label {
        font-size: 10px;
        font-weight: 800;
        color: #475569 !important;
    }

    .rag-kpi-value {
        margin-top: 2px;
        font-size: 18px;
        line-height: 1;
        font-weight: 950;
        color: #1e3a8a !important;
    }

    .rag-note {
        margin-top: 8px;
        padding: 8px 10px;
        border-radius: 11px;
        background: #ecfeff;
        border: 1px solid #a5f3fc;
        color: #155e75 !important;
        font-size: 11px;
        font-weight: 700;
    }

    .rag-code {
        color: #1e3a8a !important;
        background: #eff6ff !important;
        border: 1px solid #bfdbfe;
        border-radius: 7px;
        padding: 3px 6px;
        font-weight: 800;
        font-size: 10px;
        overflow-wrap: anywhere;
        text-align: right;
        max-width: 75%;
    }

    .rag-footer {
        text-align: center;
        color: #64748b !important;
        font-size: 11px;
        margin-top: 14px;
        margin-bottom: 6px;
    }

    textarea,
    input {
        border-radius: 12px !important;
    }

    button {
        border-radius: 12px !important;
        font-weight: 750 !important;
    }

    @media (max-width: 900px) {
        .nex-login-card {
            grid-template-columns: 1fr !important;
        }

        .nex-login-brand,
        .nex-login-panel {
            padding: 32px !important;
        }

        .nex-login-brand h1 {
            font-size: 34px;
        }
    }
    """

    theme = gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="violet",
        neutral_hue="slate",
    )

    def get_runtime(force_reload=False):
        if force_reload:
            runtime_holder["runtime"] = None
            runtime_holder["load_error"] = None

        if runtime_holder["runtime"] is None:
            try:
                runtime_holder["runtime"] = RAGRuntime()
                runtime_holder["load_error"] = None
            except Exception as e:
                runtime_holder["load_error"] = repr(e)
                raise

        return runtime_holder["runtime"]

    def reset_runtime():
        runtime_holder["runtime"] = None
        runtime_holder["load_error"] = None
        runtime_holder["last_context"] = []
        runtime_holder["last_question"] = ""
        runtime_holder["last_query_id"] = ""

        return "Runtime cache cleared. The next question will reload indexes."

    def safe_markdown_error(title, exc):
        tb = traceback.format_exc()

        return (
            f"## {title}\n\n"
            f"```text\n{repr(exc)}\n```\n\n"
            "<details><summary>Traceback</summary>\n\n"
            f"```text\n{tb}\n```"
            "\n</details>"
        )

    def short_chunk_label(chunk_id):
        if not chunk_id:
            return ""

        m = re.search(r"_chunk_(\d{6})$", str(chunk_id))

        if m:
            return f"chunk_{m.group(1)}"

        return str(chunk_id)[-12:]

    def esc(value):
        return html_lib.escape(str(value or ""))

    def hidden_status_update():
        return ""

    def login_ui(username, password):
        if validate_login(username, password):
            return (
                gr.update(visible=False),
                gr.update(visible=True),
                login_message(success=True),
            )

        return (
            gr.update(visible=True),
            gr.update(visible=False),
            login_message(
                success=False,
                error=(
                    "Invalid username or password. "
                    "Please contact the platform administrator if you need access."
                ),
            ),
        )

    def logout_ui():
        reset_runtime()

        return (
            gr.update(visible=True),
            gr.update(visible=False),
            "",
            "",
            "",
        )

    def get_index_status_dict():
        status = {
            "project_root": str(PROJECT_ROOT),
            "raw_dir": str(RAW_DIR),
            "docs_dir": str(DOCS_DIR),
            "chunks_dir": str(CHUNKS_DIR),
            "index_dir": str(INDEX_DIR),
            "bm25_dir": str(BM25_DIR),
            "vector_dir": str(VECTOR_DIR),
            "graph_dir": str(GRAPH_DIR),
            "log_dir": str(LOG_DIR),
            "report_dir": str(REPORT_DIR),
            "config_exists": config_path().exists(),
            "bm25_exists": (BM25_DIR / "bm25.pkl").exists(),
            "vectors_exists": (VECTOR_DIR / "vectors.npy").exists(),
            "faiss_exists": (VECTOR_DIR / "faiss.index").exists(),
            "graph_exists": (
                (GRAPH_DIR / "graph_edges.parquet").exists()
                or (GRAPH_DIR / "graph_edges.csv").exists()
            ),
            "documents": 0,
            "chunks": 0,
            "logs": 0,
            "runtime": "loaded" if runtime_holder["runtime"] is not None else "not loaded",
            "runtime_error": runtime_holder["load_error"],
        }

        try:
            docs_df = load_df(DOCS_DIR / "documents.parquet")
            status["documents"] = len(docs_df)
        except Exception:
            pass

        try:
            chunks_df = load_df(CHUNKS_DIR / "chunks.parquet")
            status["chunks"] = len(chunks_df)
        except Exception:
            pass

        try:
            log_path = LOG_DIR / "query_logs.jsonl"
            if log_path.exists():
                status["logs"] = len(
                    [
                        x
                        for x in log_path.read_text(encoding="utf-8").splitlines()
                        if x.strip()
                    ]
                )
        except Exception:
            pass

        return status

    def detailed_status_card():
        s = get_index_status_dict()

        ready = (
            s["bm25_exists"]
            and s["vectors_exists"]
            and s["graph_exists"]
            and s["chunks"] > 0
        )

        ready_text = (
            "<span class='rag-pill rag-pill-green'>READY</span>"
            if ready
            else "<span class='rag-pill rag-pill-amber'>NOT READY</span>"
        )

        runtime_text = (
            "<span class='rag-pill rag-pill-blue'>LOADED</span>"
            if s["runtime"] == "loaded"
            else "<span class='rag-pill rag-pill-amber'>NOT LOADED</span>"
        )

        def pill_bool(value, label):
            if value:
                return f"<span class='rag-pill rag-pill-green'>{label}</span>"
            return f"<span class='rag-pill rag-pill-red'>{label}</span>"

        try:
            config = load_config()
            chat_model = config.get("vllm", {}).get("chat_model", "")
            vllm_url = config.get("vllm", {}).get("base_url", "")
            embedding_model = config.get("local_embedding_model", "")
            embedding_device = os.getenv(
                "EMBEDDING_DEVICE",
                config.get("embedding_device", "cuda"),
            )
            embedding_batch_size = config.get("embedding_batch_size", "")
            corpus_version = config.get("corpus_version", "")
        except Exception as e:
            chat_model = f"Config load failed: {repr(e)}"
            vllm_url = ""
            embedding_model = ""
            embedding_device = ""
            embedding_batch_size = ""
            corpus_version = ""

        runtime_error_html = ""

        if s.get("runtime_error"):
            runtime_error_html = f"""
            <div class="rag-note" style="background:#fee2e2;border-color:#fca5a5;color:#991b1b !important;">
                <b>Runtime Error:</b> {esc(s["runtime_error"])}
            </div>
            """

        return f"""
        <div class="rag-card">
            <div class="rag-card-header-blue">
                <h3>System Status</h3>
            </div>

            <div class="rag-card-body">
                <div class="rag-metric-grid">
                    <div class="rag-metric">
                        <span class="rag-metric-label">Pipeline</span>
                        <span>{ready_text}</span>
                    </div>

                    <div class="rag-metric">
                        <span class="rag-metric-label">Runtime</span>
                        <span>{runtime_text}</span>
                    </div>
                </div>

                <div class="rag-kpi-row">
                    <div class="rag-kpi">
                        <div class="rag-kpi-label">Documents</div>
                        <div class="rag-kpi-value">{s["documents"]}</div>
                    </div>

                    <div class="rag-kpi">
                        <div class="rag-kpi-label">Chunks</div>
                        <div class="rag-kpi-value">{s["chunks"]}</div>
                    </div>

                    <div class="rag-kpi">
                        <div class="rag-kpi-label">Logs</div>
                        <div class="rag-kpi-value">{s["logs"]}</div>
                    </div>
                </div>

                <div style="display:flex;gap:6px;flex-wrap:wrap;margin:8px 0 12px 0;">
                    {pill_bool(s["config_exists"], "CONFIG")}
                    {pill_bool(s["bm25_exists"], "BM25")}
                    {pill_bool(s["vectors_exists"], "VECTORS")}
                    {pill_bool(s["faiss_exists"], "FAISS")}
                    {pill_bool(s["graph_exists"], "GRAPH")}
                </div>

                <div class="rag-metric-grid">
                    <div class="rag-metric">
                        <span class="rag-metric-label">Platform</span>
                        <span class="rag-code">{esc(PLATFORM_NAME)}</span>
                    </div>

                    <div class="rag-metric">
                        <span class="rag-metric-label">Corpus Version</span>
                        <span class="rag-code">{esc(corpus_version)}</span>
                    </div>

                    <div class="rag-metric">
                        <span class="rag-metric-label">Project Root</span>
                        <span class="rag-code">{esc(PROJECT_ROOT)}</span>
                    </div>

                    <div class="rag-metric">
                        <span class="rag-metric-label">Raw Docs Dir</span>
                        <span class="rag-code">{esc(RAW_DIR)}</span>
                    </div>

                    <div class="rag-metric">
                        <span class="rag-metric-label">Docs Dir</span>
                        <span class="rag-code">{esc(DOCS_DIR)}</span>
                    </div>

                    <div class="rag-metric">
                        <span class="rag-metric-label">Chunks Dir</span>
                        <span class="rag-code">{esc(CHUNKS_DIR)}</span>
                    </div>

                    <div class="rag-metric">
                        <span class="rag-metric-label">Index Dir</span>
                        <span class="rag-code">{esc(INDEX_DIR)}</span>
                    </div>

                    <div class="rag-metric">
                        <span class="rag-metric-label">Chat Model</span>
                        <span class="rag-code">{esc(chat_model)}</span>
                    </div>

                    <div class="rag-metric">
                        <span class="rag-metric-label">vLLM Base URL</span>
                        <span class="rag-code">{esc(vllm_url)}</span>
                    </div>

                    <div class="rag-metric">
                        <span class="rag-metric-label">Embedding Model</span>
                        <span class="rag-code">{esc(embedding_model)}</span>
                    </div>

                    <div class="rag-metric">
                        <span class="rag-metric-label">Embedding Device</span>
                        <span class="rag-code">{esc(embedding_device)}</span>
                    </div>

                    <div class="rag-metric">
                        <span class="rag-metric-label">Embedding Batch Size</span>
                        <span class="rag-code">{esc(embedding_batch_size)}</span>
                    </div>
                </div>

                {runtime_error_html}

                <div class="rag-note">
                    This panel shows corpus, index, runtime, model, and path status.
                </div>
            </div>
        </div>
        """

    def refresh_status():
        status = []

        status.append(f"**Platform:** `{PLATFORM_NAME}`")
        status.append(f"**Project root:** `{PROJECT_ROOT}`")
        status.append(f"**Raw docs dir:** `{RAW_DIR}`")
        status.append(f"**Docs dir:** `{DOCS_DIR}`")
        status.append(f"**Chunks dir:** `{CHUNKS_DIR}`")
        status.append(f"**Index dir:** `{INDEX_DIR}`")
        status.append(f"**Log dir:** `{LOG_DIR}`")

        try:
            config = load_config()
            status.append(f"**Corpus version:** `{config.get('corpus_version')}`")
            status.append(f"**Chat model:** `{config.get('vllm', {}).get('chat_model')}`")
            status.append(f"**vLLM base URL:** `{config.get('vllm', {}).get('base_url')}`")
            status.append(f"**Embedding model:** `{config.get('local_embedding_model')}`")
            status.append(
                f"**Embedding device:** "
                f"`{os.getenv('EMBEDDING_DEVICE', config.get('embedding_device', 'cuda'))}`"
            )
            status.append(f"**Embedding batch size:** `{config.get('embedding_batch_size')}`")
        except Exception as e:
            status.append(f"**Config:** failed to load `{repr(e)}`")

        try:
            docs_df = load_df(DOCS_DIR / "documents.parquet")
            status.append(f"**Documents:** `{len(docs_df)}`")
        except Exception:
            status.append("**Documents:** not found")

        try:
            chunks_df = load_df(CHUNKS_DIR / "chunks.parquet")
            status.append(f"**Chunks:** `{len(chunks_df)}`")
        except Exception:
            status.append("**Chunks:** not found")

        status.append(f"**Config exists:** `{config_path().exists()}`")
        status.append(f"**BM25 index exists:** `{(BM25_DIR / 'bm25.pkl').exists()}`")
        status.append(f"**Vector index exists:** `{(VECTOR_DIR / 'vectors.npy').exists()}`")
        status.append(f"**FAISS index exists:** `{(VECTOR_DIR / 'faiss.index').exists()}`")
        status.append(
            f"**Graph edges exists:** "
            f"`{(GRAPH_DIR / 'graph_edges.parquet').exists() or (GRAPH_DIR / 'graph_edges.csv').exists()}`"
        )

        if runtime_holder["runtime"] is not None:
            status.append("**Runtime:** loaded")
        elif runtime_holder["load_error"]:
            status.append(f"**Runtime load error:** `{runtime_holder['load_error']}`")
        else:
            status.append("**Runtime:** not loaded yet")

        return "\n\n".join(status)

    def upload_files_ui(files):
        ensure_dirs()

        if not files:
            return "No files selected.", refresh_status(), hidden_status_update()

        copied = []
        skipped = []

        config = load_config()
        supported = set(config.get("supported_extensions", []))

        for file_path in files:
            try:
                src = Path(file_path)
                ext = src.suffix.lower()

                if ext not in supported:
                    skipped.append(f"{src.name} unsupported extension `{ext}`")
                    continue

                dst = RAW_DIR / src.name

                if dst.exists():
                    stem = dst.stem
                    suffix = dst.suffix
                    dst = RAW_DIR / f"{stem}_{int(time.time())}{suffix}"

                shutil.copy2(src, dst)
                copied.append(dst.name)

            except Exception as e:
                skipped.append(f"{file_path}: {repr(e)}")

        msg = "## Upload Result\n\n"

        if copied:
            msg += "### Uploaded\n"
            msg += "\n".join([f"- `{x}`" for x in copied])
            msg += "\n\n"

        if skipped:
            msg += "### Skipped / Failed\n"
            msg += "\n".join([f"- {x}" for x in skipped])
            msg += "\n\n"

        msg += f"Files are available in `{RAW_DIR}`."

        return msg, refresh_status(), hidden_status_update()

    def setup_ui():
        try:
            command_setup()
            return "Setup completed successfully.", refresh_status(), hidden_status_update()
        except Exception as e:
            return safe_markdown_error("Setup failed", e), refresh_status(), hidden_status_update()

    def ingest_ui():
        try:
            command_ingest()
            reset_runtime()
            return "Ingest completed successfully.", refresh_status(), hidden_status_update()
        except Exception as e:
            return safe_markdown_error("Ingest failed", e), refresh_status(), hidden_status_update()

    def index_ui():
        try:
            command_index(
                embedding_model="sentence-transformers/all-MiniLM-L6-v2",
                embedding_device="cuda",
                embedding_batch_size=16,
            )
            reset_runtime()
            return "Indexing completed successfully.", refresh_status(), hidden_status_update()
        except Exception as e:
            return safe_markdown_error("Indexing failed", e), refresh_status(), hidden_status_update()

    def pipeline_ui():
        try:
            command_setup()
            command_ingest()
            command_index(
                embedding_model="sentence-transformers/all-MiniLM-L6-v2",
                embedding_device="cuda",
                embedding_batch_size=16,
            )
            reset_runtime()
            return "Pipeline completed successfully.", refresh_status(), hidden_status_update()
        except Exception as e:
            return safe_markdown_error("Pipeline failed", e), refresh_status(), hidden_status_update()

    def upload_ingest_index_ui(files):
        upload_msg, _, _ = upload_files_ui(files)

        try:
            command_ingest()
            command_index(
                embedding_model="sentence-transformers/all-MiniLM-L6-v2",
                embedding_device="cuda",
                embedding_batch_size=16,
            )
            reset_runtime()

            msg = (
                upload_msg
                + "\n\n---\n\n"
                + "Ingest and indexing completed successfully."
            )

            return msg, refresh_status(), hidden_status_update()

        except Exception as e:
            msg = (
                upload_msg
                + "\n\n---\n\n"
                + safe_markdown_error("Upload succeeded, but ingest/index failed", e)
            )

            return msg, refresh_status(), hidden_status_update()

    def make_knowledge_graph_figure(ctx=None, max_nodes=60, source_filter=""):
        try:
            import matplotlib
            matplotlib.use("Agg", force=True)
            import matplotlib.pyplot as plt
            import networkx as nx
        except Exception as e:
            print("Knowledge graph visualization dependencies missing:", repr(e))
            return None

        max_nodes = int(max_nodes or 60)
        source_filter = str(source_filter or "").strip().lower()

        fig, ax = plt.subplots(figsize=(13, 8))

        try:
            chunks_df = load_df(CHUNKS_DIR / "chunks.parquet")
            edges_df = load_df(GRAPH_DIR / "graph_edges.parquet")
        except Exception as e:
            ax.text(
                0.5,
                0.5,
                "Knowledge graph is not available yet.\n\n"
                "Run ingest and index first.\n\n"
                f"Error: {repr(e)}",
                ha="center",
                va="center",
                fontsize=11,
            )
            ax.axis("off")
            fig.tight_layout()
            return fig

        if chunks_df.empty:
            ax.text(
                0.5,
                0.5,
                "No chunks found. Run ingest first.",
                ha="center",
                va="center",
                fontsize=11,
            )
            ax.axis("off")
            fig.tight_layout()
            return fig

        if edges_df is None:
            edges_df = pd.DataFrame(columns=["src", "dst", "edge_type"])

        chunk_meta = chunks_df.set_index("chunk_id").to_dict("index")
        retrieved_ids = set()

        if ctx:
            retrieved_ids = {
                str(c.get("chunk_id"))
                for c in ctx
                if c.get("chunk_id")
            }

            if edges_df.empty:
                node_ids = list(retrieved_ids)[:max_nodes]
                plot_edges = pd.DataFrame(columns=["src", "dst", "edge_type"])
            else:
                neighbor_edges = edges_df[
                    edges_df["src"].astype(str).isin(retrieved_ids)
                    | edges_df["dst"].astype(str).isin(retrieved_ids)
                ].copy()

                node_ids = set(retrieved_ids)
                node_ids.update(neighbor_edges["src"].astype(str).tolist())
                node_ids.update(neighbor_edges["dst"].astype(str).tolist())
                node_ids = list(node_ids)[:max_nodes]

                plot_edges = neighbor_edges[
                    neighbor_edges["src"].astype(str).isin(node_ids)
                    & neighbor_edges["dst"].astype(str).isin(node_ids)
                ].copy()

            title = "Query Knowledge Graph: Retrieved Chunks + Neighbors"

        else:
            filtered_chunks = chunks_df.copy()

            if source_filter:
                filtered_chunks = filtered_chunks[
                    filtered_chunks["file_name"].astype(str).str.lower().str.contains(
                        source_filter,
                        na=False,
                        regex=False,
                    )
                    | filtered_chunks["source_path"].astype(str).str.lower().str.contains(
                        source_filter,
                        na=False,
                        regex=False,
                    )
                ]

            if filtered_chunks.empty:
                ax.text(
                    0.5,
                    0.5,
                    "No chunks matched the source filter.",
                    ha="center",
                    va="center",
                    fontsize=11,
                )
                ax.axis("off")
                fig.tight_layout()
                return fig

            node_ids = filtered_chunks["chunk_id"].astype(str).head(max_nodes).tolist()

            if edges_df.empty:
                plot_edges = pd.DataFrame(columns=["src", "dst", "edge_type"])
            else:
                plot_edges = edges_df[
                    edges_df["src"].astype(str).isin(node_ids)
                    & edges_df["dst"].astype(str).isin(node_ids)
                ].copy()

            title = "Corpus Knowledge Graph Sample"

        G = nx.DiGraph()

        for cid in node_ids:
            meta = chunk_meta.get(cid, {})

            G.add_node(
                cid,
                label=short_chunk_label(cid),
                file_name=meta.get("file_name", ""),
                chunk_index=meta.get("chunk_index", ""),
                retrieved=cid in retrieved_ids,
            )

        for _, row in plot_edges.iterrows():
            src = str(row.get("src", ""))
            dst = str(row.get("dst", ""))

            if src in G.nodes and dst in G.nodes:
                G.add_edge(src, dst, edge_type=str(row.get("edge_type", "")))

        if len(G.nodes) == 0:
            ax.text(
                0.5,
                0.5,
                "No graph nodes available to display.",
                ha="center",
                va="center",
                fontsize=11,
            )
            ax.axis("off")
            fig.tight_layout()
            return fig

        if len(G.nodes) == 1:
            only_node = list(G.nodes)[0]
            pos = {only_node: (0.0, 0.0)}
        else:
            pos = nx.spring_layout(G, seed=42, k=0.9)

        node_colors = []
        node_sizes = []

        for node in G.nodes:
            if G.nodes[node].get("retrieved"):
                node_colors.append("#f97316")
                node_sizes.append(1250)
            else:
                node_colors.append("#60a5fa")
                node_sizes.append(850)

        nx.draw_networkx_edges(
            G,
            pos,
            ax=ax,
            arrows=True,
            arrowstyle="-|>",
            arrowsize=12,
            width=1.2,
            alpha=0.45,
            edge_color="#64748b",
        )

        nx.draw_networkx_nodes(
            G,
            pos,
            ax=ax,
            node_color=node_colors,
            node_size=node_sizes,
            alpha=0.92,
            linewidths=1.0,
            edgecolors="#111827",
        )

        labels = {
            node: G.nodes[node].get("label", short_chunk_label(node))
            for node in G.nodes
        }

        nx.draw_networkx_labels(
            G,
            pos,
            labels=labels,
            ax=ax,
            font_size=8,
            font_color="#111827",
        )

        ax.set_title(
            f"{title}\nNodes: {len(G.nodes)} | Edges: {len(G.edges)}",
            fontsize=13,
        )

        legend_text = (
            "Orange = retrieved chunks | Blue = neighboring chunks"
            if ctx
            else "Blue = corpus chunk nodes | Arrows = next/previous links"
        )

        ax.text(
            0.01,
            0.01,
            legend_text,
            transform=ax.transAxes,
            fontsize=9,
            verticalalignment="bottom",
        )

        ax.axis("off")
        fig.tight_layout()

        return fig

    def corpus_graph_ui(source_filter, max_nodes):
        return make_knowledge_graph_figure(
            ctx=None,
            max_nodes=max_nodes,
            source_filter=source_filter,
        )

    def confidence_badge(confidence):
        try:
            confidence = float(confidence)
        except Exception:
            confidence = 0.0

        if confidence >= 0.30:
            label = "High"
            pill_class = "rag-pill-green"
        elif confidence >= 0.20:
            label = "Medium"
            pill_class = "rag-pill-amber"
        else:
            label = "Low"
            pill_class = "rag-pill-red"

        return (
            f"<span class='rag-pill {pill_class}'>"
            f"{label} · {confidence:.4f}"
            f"</span>"
        )

    def format_sources_markdown(ctx):
        if not ctx:
            return "No context retrieved."

        lines = []

        for i, c in enumerate(ctx, 1):
            lines.append(
                f"### Source {i}\n"
                f"- **Chunk ID:** `{c.get('chunk_id', '')}`\n"
                f"- **File:** `{c.get('file_name', '')}`\n"
                f"- **Hybrid score:** `{c.get('hybrid_score', 0):.4f}`\n"
                f"- **BM25:** `{c.get('bm25_score', 0):.4f}`\n"
                f"- **Vector:** `{c.get('vector_score', 0):.4f}`\n"
                f"- **Graph:** `{c.get('graph_score', 0):.4f}`\n\n"
                f"```text\n{str(c.get('text', ''))[:1800]}\n```"
            )

        return "\n\n".join(lines)

    def sources_dataframe(ctx):
        rows = []

        for i, c in enumerate(ctx or [], 1):
            rows.append(
                {
                    "rank": i,
                    "chunk_id": c.get("chunk_id", ""),
                    "file_name": c.get("file_name", ""),
                    "hybrid_score": round(float(c.get("hybrid_score", 0)), 4),
                    "bm25_score": round(float(c.get("bm25_score", 0)), 4),
                    "vector_score": round(float(c.get("vector_score", 0)), 4),
                    "graph_score": round(float(c.get("graph_score", 0)), 4),
                    "preview": str(c.get("text", ""))[:220],
                }
            )

        return pd.DataFrame(
            rows,
            columns=[
                "rank",
                "chunk_id",
                "file_name",
                "hybrid_score",
                "bm25_score",
                "vector_score",
                "graph_score",
                "preview",
            ],
        )

    def ask_ui(question, show_sources, force_reload_runtime):
        question = str(question or "").strip()

        if not question:
            empty_meta = """
            <div class="rag-card">
                <div class="rag-card-header-green">
                    <h3>Answer Diagnostics</h3>
                </div>
                <div class="rag-card-body">
                    <div class="rag-note">
                        Enter a question to retrieve context and generate a grounded answer.
                    </div>
                </div>
            </div>
            """

            return (
                "Please enter a question.",
                empty_meta,
                pd.DataFrame(),
                make_knowledge_graph_figure(ctx=None, max_nodes=40),
                "",
                hidden_status_update(),
            )

        try:
            runtime = get_runtime(force_reload=force_reload_runtime)
            qid, state = runtime.ask_state(question)

            answer = state.get("final_answer", "")
            confidence = state.get("confidence", 0.0)
            ctx = state.get("context", [])

            runtime_holder["last_context"] = ctx
            runtime_holder["last_question"] = question
            runtime_holder["last_query_id"] = qid

            citation_check = state.get("citation_check", {})
            citations_ok = citation_check.get("ok", "n/a") if citation_check else "n/a"

            if citations_ok is True:
                citation_html = "<span class='rag-pill rag-pill-green'>VALID</span>"
                cited_symbol = "✓"
            elif citations_ok is False:
                citation_html = "<span class='rag-pill rag-pill-red'>INVALID</span>"
                cited_symbol = "!"
            else:
                citation_html = "<span class='rag-pill rag-pill-amber'>N/A</span>"
                cited_symbol = "-"

            source_count = len(
                set(c.get("file_name", "") for c in ctx if c.get("file_name"))
            )

            meta_html = f"""
            <div class="rag-card">
                <div class="rag-card-header-green">
                    <h3>Answer Diagnostics</h3>
                </div>

                <div class="rag-card-body">
                    <div class="rag-metric-grid">
                        <div class="rag-metric">
                            <span class="rag-metric-label">Confidence</span>
                            <span>{confidence_badge(confidence)}</span>
                        </div>

                        <div class="rag-metric">
                            <span class="rag-metric-label">Citations</span>
                            <span>{citation_html}</span>
                        </div>
                    </div>

                    <div class="rag-kpi-row">
                        <div class="rag-kpi">
                            <div class="rag-kpi-label">Chunks</div>
                            <div class="rag-kpi-value">{len(ctx)}</div>
                        </div>

                        <div class="rag-kpi">
                            <div class="rag-kpi-label">Sources</div>
                            <div class="rag-kpi-value">{source_count}</div>
                        </div>

                        <div class="rag-kpi">
                            <div class="rag-kpi-label">Cited</div>
                            <div class="rag-kpi-value">{cited_symbol}</div>
                        </div>
                    </div>

                    <div class="rag-metric">
                        <span class="rag-metric-label">Query ID</span>
                        <span class="rag-code">{esc(qid)}</span>
                    </div>

                    <div class="rag-note">
                        Answers are generated only from retrieved document context.
                    </div>
                </div>
            </div>
            """

            sources_md = format_sources_markdown(ctx) if show_sources else ""
            kg_fig = make_knowledge_graph_figure(ctx=ctx, max_nodes=60)

            return (
                answer,
                meta_html,
                sources_dataframe(ctx),
                kg_fig,
                sources_md,
                hidden_status_update(),
            )

        except Exception as e:
            msg = (
                "## Failed to answer\n\n"
                "Common causes:\n"
                "- You have not uploaded documents\n"
                "- You have not run ingest/index\n"
                "- vLLM endpoint is not running or not reachable\n"
                "- Required packages are missing\n\n"
                f"```text\n{repr(e)}\n```"
            )

            failed_meta = """
            <div class="rag-card">
                <div class="rag-card-header-green">
                    <h3>Answer Diagnostics</h3>
                </div>
                <div class="rag-card-body">
                    <div class="rag-metric">
                        <span class="rag-metric-label">Status</span>
                        <span class="rag-pill rag-pill-red">FAILED</span>
                    </div>
                    <div class="rag-note">
                        Check pipeline status, indexes, package availability, and vLLM connectivity.
                    </div>
                </div>
            </div>
            """

            return (
                msg,
                failed_meta,
                pd.DataFrame(),
                make_knowledge_graph_figure(ctx=None, max_nodes=40),
                "",
                hidden_status_update(),
            )

    def load_documents_ui():
        try:
            docs_df = load_df(DOCS_DIR / "documents.parquet")

            keep_cols = [
                c
                for c in [
                    "file_name",
                    "extension",
                    "word_count",
                    "quality",
                    "status",
                    "source_path",
                    "doc_id",
                ]
                if c in docs_df.columns
            ]

            return docs_df[keep_cols].tail(200)

        except Exception:
            return pd.DataFrame(
                columns=[
                    "file_name",
                    "extension",
                    "word_count",
                    "quality",
                    "status",
                    "source_path",
                    "doc_id",
                ]
            )

    def load_chunks_ui(file_filter):
        try:
            chunks_df = load_df(CHUNKS_DIR / "chunks.parquet")
            file_filter = str(file_filter or "").strip().lower()

            if file_filter:
                chunks_df = chunks_df[
                    chunks_df["file_name"].astype(str).str.lower().str.contains(
                        file_filter,
                        na=False,
                        regex=False,
                    )
                    | chunks_df["source_path"].astype(str).str.lower().str.contains(
                        file_filter,
                        na=False,
                        regex=False,
                    )
                ]

            keep_cols = [
                c
                for c in [
                    "chunk_id",
                    "file_name",
                    "chunk_index",
                    "word_count",
                    "quality",
                    "source_path",
                    "chunk_text",
                ]
                if c in chunks_df.columns
            ]

            out = chunks_df[keep_cols].head(300).copy()

            if "chunk_text" in out.columns:
                out["chunk_text"] = out["chunk_text"].astype(str).str[:350]

            return out

        except Exception:
            return pd.DataFrame(
                columns=[
                    "chunk_id",
                    "file_name",
                    "chunk_index",
                    "word_count",
                    "quality",
                    "source_path",
                    "chunk_text",
                ]
            )

    def load_logs_ui():
        log_path = LOG_DIR / "query_logs.jsonl"

        rows = []

        if log_path.exists():
            for line in log_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except Exception:
                        pass

        if not rows:
            return pd.DataFrame(
                columns=[
                    "query_id",
                    "ts",
                    "question",
                    "confidence",
                    "final_answer",
                ]
            )

        df = pd.DataFrame(rows)

        keep_cols = [
            c
            for c in [
                "query_id",
                "ts",
                "question",
                "confidence",
                "final_answer",
            ]
            if c in df.columns
        ]

        return df[keep_cols].tail(100)

    def clear_logs_ui():
        log_path = LOG_DIR / "query_logs.jsonl"

        if log_path.exists():
            backup = LOG_DIR / f"query_logs_backup_{int(time.time())}.jsonl"
            shutil.copy2(log_path, backup)
            log_path.unlink()

            return (
                f"Logs cleared. Backup saved to `{backup}`.",
                load_logs_ui(),
                hidden_status_update(),
            )

        return "No logs found.", load_logs_ui(), hidden_status_update()

    def eval_ui():
        try:
            command_eval()

            try:
                res_df = load_df(REPORT_DIR / "eval_results.parquet")
            except Exception:
                res_df = pd.DataFrame()

            return "Evaluation completed.", res_df

        except Exception as e:
            return safe_markdown_error("Evaluation failed", e), pd.DataFrame()

    with gr.Blocks(
        title=PLATFORM_NAME,
        theme=theme,
        css=css,
    ) as demo:

        login_container = gr.Column(visible=True)
        app_container = gr.Column(visible=False)

        with login_container:
            with gr.Column(elem_classes=["nex-login-shell"]):
                with gr.Row(elem_classes=["nex-login-card"]):
                    with gr.Column(elem_classes=["nex-login-brand"]):
                        gr.HTML(
                            f"""
                            <div class="nex-login-logo">◆</div>
                            <span class="nex-login-badge">Secure Agentic AI Workspace</span>

                            <h1>{PLATFORM_NAME}</h1>

                            <p>
                                Enterprise-style intelligence workspace for hybrid RAG,
                                graph expansion, citation-grounded answers, corpus inspection,
                                evaluation, and operational visibility.
                            </p>

                            <div>
                                <span class="nex-login-badge">BM25 Retrieval</span>
                                <span class="nex-login-badge">Vector Search</span>
                                <span class="nex-login-badge">Knowledge Graph</span>
                                <span class="nex-login-badge">vLLM Compatible</span>
                                <span class="nex-login-badge">Grounded Citations</span>
                            </div>
                            """
                        )

                    with gr.Column(elem_classes=["nex-login-panel"]):
                        gr.HTML(
                            """
                            <h2>Access Portal</h2>
                            <p>
                                Sign in with an authorized account to continue to the
                                NexAgent Intelligence workspace.
                            </p>
                            """
                        )

                        login_username = gr.Textbox(
                            label="Username",
                            placeholder="Enter username",
                        )

                        login_password = gr.Textbox(
                            label="Password",
                            placeholder="Enter password",
                            type="password",
                        )

                        login_button = gr.Button(
                            "Login to NexAgent",
                            variant="primary",
                        )

                        login_status = gr.Markdown()


        with app_container:
            gr.HTML(
                f"""
                <div class="rag-hero">
                    <h1>{PLATFORM_NAME}</h1>
                    <p>{PLATFORM_TAGLINE}</p>

                    <span class="rag-badge">BM25 + Vector + Graph</span>
                    <span class="rag-badge">Citation Grounded</span>
                    <span class="rag-badge">Secure Workspace</span>
                </div>
                """
            )

            with gr.Row():
                gr.Markdown(
                    """
                    ### Demo Flow

                    **Upload files → Ingest + Index → Ask question → Verify sources, citations, and graph.**
                    """
                )
                logout_button = gr.Button("Logout", variant="secondary")

            hidden_status_md = gr.Markdown(visible=False)
            hidden_status_html = gr.HTML(value="", visible=False)

            with gr.Tab("Ask"):
                with gr.Row():
                    with gr.Column(scale=7):
                        question = gr.Textbox(
                            label="Question",
                            placeholder="Ask a question from your uploaded documents...",
                            lines=4,
                        )

                        with gr.Row():
                            show_sources = gr.Checkbox(
                                label="Show retrieved source text",
                                value=True,
                            )

                            force_reload_runtime = gr.Checkbox(
                                label="Force reload runtime",
                                value=False,
                            )

                        with gr.Row():
                            ask_btn = gr.Button("Ask", variant="primary")
                            reset_runtime_btn = gr.Button("Reset Runtime Cache")

                        answer = gr.Markdown(label="Answer")

                    with gr.Column(scale=3):
                        meta = gr.HTML(label="Diagnostics")

                source_table = gr.Dataframe(
                    label="Retrieved Sources",
                    wrap=True,
                    interactive=False,
                )

                kg_plot = gr.Plot(label="Query Knowledge Graph")

                with gr.Accordion("Retrieved Source Text", open=False):
                    sources = gr.Markdown(label="Sources")

                ask_btn.click(
                    fn=ask_ui,
                    inputs=[question, show_sources, force_reload_runtime],
                    outputs=[
                        answer,
                        meta,
                        source_table,
                        kg_plot,
                        sources,
                        hidden_status_html,
                    ],
                )

                question.submit(
                    fn=ask_ui,
                    inputs=[question, show_sources, force_reload_runtime],
                    outputs=[
                        answer,
                        meta,
                        source_table,
                        kg_plot,
                        sources,
                        hidden_status_html,
                    ],
                )

                reset_runtime_btn.click(
                    fn=reset_runtime,
                    inputs=[],
                    outputs=[answer],
                )

            with gr.Tab("Upload & Index"):
                gr.Markdown(
                    """
                    ## Upload Documents

                    Supported extensions are controlled by your config:

                    `.txt`, `.md`, `.csv`, `.json`, `.html`, `.htm`, `.pdf`, `.docx`

                    Uploaded files are copied into your configured raw data folder.
                    """
                )

                upload_files = gr.File(
                    label="Upload documents",
                    file_count="multiple",
                    type="filepath",
                )

                with gr.Row():
                    upload_btn = gr.Button("Upload Only")
                    upload_index_btn = gr.Button(
                        "Upload + Ingest + Build Index",
                        variant="primary",
                    )

                upload_output = gr.Markdown()

                upload_btn.click(
                    fn=upload_files_ui,
                    inputs=[upload_files],
                    outputs=[upload_output, hidden_status_md, hidden_status_html],
                )

                upload_index_btn.click(
                    fn=upload_ingest_index_ui,
                    inputs=[upload_files],
                    outputs=[upload_output, hidden_status_md, hidden_status_html],
                )

                gr.Markdown(
                    """
                    ### Manual Pipeline Controls

                    Use these if you already placed files manually in `data/raw`.
                    """
                )

                with gr.Row():
                    setup_btn = gr.Button("Setup")
                    ingest_btn = gr.Button("Ingest")
                    index_btn = gr.Button("Build Indexes")
                    pipeline_btn = gr.Button("Run Full Pipeline", variant="primary")

                pipeline_output = gr.Markdown()

                setup_btn.click(
                    fn=setup_ui,
                    inputs=[],
                    outputs=[pipeline_output, hidden_status_md, hidden_status_html],
                )

                ingest_btn.click(
                    fn=ingest_ui,
                    inputs=[],
                    outputs=[pipeline_output, hidden_status_md, hidden_status_html],
                )

                index_btn.click(
                    fn=index_ui,
                    inputs=[],
                    outputs=[pipeline_output, hidden_status_md, hidden_status_html],
                )

                pipeline_btn.click(
                    fn=pipeline_ui,
                    inputs=[],
                    outputs=[pipeline_output, hidden_status_md, hidden_status_html],
                )

            with gr.Tab("Knowledge Graph"):
                gr.Markdown(
                    """
                    ## Corpus Knowledge Graph

                    - Nodes are chunks
                    - Arrows are neighboring chunk links
                    - Query view highlights retrieved chunks
                    """
                )

                with gr.Row():
                    kg_filter = gr.Textbox(
                        label="Filter by file name or source path",
                        placeholder="Example: policy, handbook, gnu",
                        value="",
                    )

                    kg_max_nodes = gr.Slider(
                        label="Max nodes",
                        minimum=10,
                        maximum=200,
                        value=60,
                        step=10,
                    )

                kg_refresh_btn = gr.Button("Refresh Knowledge Graph", variant="primary")

                corpus_kg_plot = gr.Plot(label="Corpus Knowledge Graph")

                kg_refresh_btn.click(
                    fn=corpus_graph_ui,
                    inputs=[kg_filter, kg_max_nodes],
                    outputs=[corpus_kg_plot],
                )

            with gr.Tab("Corpus Browser"):
                gr.Markdown(
                    """
                    ## Corpus Browser

                    Inspect ingested documents and generated chunks.
                    """
                )

                with gr.Row():
                    refresh_docs_btn = gr.Button("Refresh Documents")
                    refresh_chunks_btn = gr.Button("Refresh Chunks")

                docs_table = gr.Dataframe(
                    label="Documents",
                    value=load_documents_ui(),
                    wrap=True,
                    interactive=False,
                )

                chunk_filter = gr.Textbox(
                    label="Filter chunks by file/source",
                    placeholder="Optional filter",
                )

                chunks_table = gr.Dataframe(
                    label="Chunks",
                    value=load_chunks_ui(""),
                    wrap=True,
                    interactive=False,
                )

                refresh_docs_btn.click(
                    fn=load_documents_ui,
                    inputs=[],
                    outputs=[docs_table],
                )

                refresh_chunks_btn.click(
                    fn=load_chunks_ui,
                    inputs=[chunk_filter],
                    outputs=[chunks_table],
                )

                chunk_filter.submit(
                    fn=load_chunks_ui,
                    inputs=[chunk_filter],
                    outputs=[chunks_table],
                )

            with gr.Tab("Evaluation"):
                gr.Markdown(
                    """
                    ## Evaluation

                    Runs your existing evaluation command.

                    Edit `eval_questions.csv` in the project root to define test cases.
                    """
                )

                eval_btn = gr.Button("Run Evaluation", variant="primary")
                eval_output = gr.Markdown()
                eval_table = gr.Dataframe(label="Evaluation Results", wrap=True)

                eval_btn.click(
                    fn=eval_ui,
                    inputs=[],
                    outputs=[eval_output, eval_table],
                )

            with gr.Tab("Logs"):
                gr.Markdown(
                    """
                    ## Query Logs

                    Review recent questions and answers.
                    """
                )

                with gr.Row():
                    logs_btn = gr.Button("Refresh Logs")
                    clear_logs_btn = gr.Button("Clear Logs")

                logs_output = gr.Markdown()

                logs_df = gr.Dataframe(
                    label="Recent Queries",
                    value=load_logs_ui(),
                    wrap=True,
                    interactive=False,
                )

                logs_btn.click(
                    fn=load_logs_ui,
                    inputs=[],
                    outputs=[logs_df],
                )

                clear_logs_btn.click(
                    fn=clear_logs_ui,
                    inputs=[],
                    outputs=[logs_output, logs_df, hidden_status_html],
                )

            with gr.Tab("Status"):
                gr.Markdown("## System Status")

                status_card_output = gr.HTML(value=detailed_status_card())

                status_btn = gr.Button("Refresh Status", variant="primary")

                status_btn.click(
                    fn=detailed_status_card,
                    inputs=[],
                    outputs=[status_card_output],
                )

                with gr.Accordion("Raw Status Details", open=False):
                    status_output = gr.Markdown(value=refresh_status())

                    status_raw_btn = gr.Button("Refresh Raw Details")

                    status_raw_btn.click(
                        fn=refresh_status,
                        inputs=[],
                        outputs=[status_output],
                    )

            gr.HTML(
                f"""
                <div class="rag-footer">
                    {PLATFORM_NAME} · Hybrid Retrieval · Graph Expansion · Citation Grounding
                </div>
                """
            )

        login_button.click(
            fn=login_ui,
            inputs=[login_username, login_password],
            outputs=[login_container, app_container, login_status],
        )

        login_password.submit(
            fn=login_ui,
            inputs=[login_username, login_password],
            outputs=[login_container, app_container, login_status],
        )

        logout_button.click(
            fn=logout_ui,
            inputs=[],
            outputs=[
                login_container,
                app_container,
                login_username,
                login_password,
                login_status,
            ],
        )

    print(f"Starting {PLATFORM_NAME} UI...")
    print(f"Host: {host}")
    print(f"Port: {port}")
    print(f"Share: {share}")
    print(f"Inline: {inline}")
    print("Login username env: NEXAGENT_USERNAME")
    print("Login password env: NEXAGENT_PASSWORD")

    demo.launch(
        server_name=host,
        server_port=port,
        share=share,
        inline=inline,
        show_error=True,
    )

# =============================================================================
# Pipeline
# =============================================================================

def command_pipeline(
    embedding_model=None,
    embedding_device=None,
    embedding_batch_size=None,
):
    command_setup()
    command_ingest()
    command_index(
        embedding_model=embedding_model or "sentence-transformers/all-MiniLM-L6-v2",
        embedding_device=embedding_device or "cuda",
        embedding_batch_size=embedding_batch_size or 16,
    )

    print("\nPipeline complete.")
    print("Ask with:")
    print('python agentic_rag_single.py ask "your question here"')
    print("Or launch UI with:")
    print("python agentic_rag_single.py ui")


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Single-file Agentic RAG pipeline"
    )

    sub = parser.add_subparsers(dest="command")

    sub.add_parser("setup")
    sub.add_parser("ingest")
    sub.add_parser("eval")
    sub.add_parser("logs")

    index_parser = sub.add_parser("index")
    index_parser.add_argument(
        "--embedding-model",
        default=None,
        help="SentenceTransformer embedding model to use.",
    )
    index_parser.add_argument(
        "--embedding-device",
        default=None,
        help="Embedding device: cuda, cuda, mps, etc.",
    )
    index_parser.add_argument(
        "--embedding-batch-size",
        type=int,
        default=None,
        help="Embedding batch size.",
    )

    pipeline_parser = sub.add_parser("pipeline")
    pipeline_parser.add_argument(
        "--embedding-model",
        default=None,
        help="SentenceTransformer embedding model to use.",
    )
    pipeline_parser.add_argument(
        "--embedding-device",
        default=None,
        help="Embedding device: cuda, cuda, mps, etc.",
    )
    pipeline_parser.add_argument(
        "--embedding-batch-size",
        type=int,
        default=None,
        help="Embedding batch size.",
    )

    ask_parser = sub.add_parser("ask")
    ask_parser.add_argument(
        "question",
        nargs="*",
        help="Question to ask",
    )

    ui_parser = sub.add_parser("ui")
    ui_parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Host for Gradio UI. Use 0.0.0.0 inside containers.",
    )
    ui_parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Port for Gradio UI.",
    )
    ui_parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public Gradio share link.",
    )
    ui_parser.add_argument(
        "--inline",
        action="store_true",
        help="Render inline when launched from a notebook environment.",
    )

    args = parser.parse_args()

    if args.command == "setup":
        command_setup()

    elif args.command == "ingest":
        command_ingest()

    elif args.command == "index":
        command_index(
            embedding_model=args.embedding_model,
            embedding_device=args.embedding_device,
            embedding_batch_size=args.embedding_batch_size,
        )

    elif args.command == "pipeline":
        command_pipeline(
            embedding_model=args.embedding_model,
            embedding_device=args.embedding_device,
            embedding_batch_size=args.embedding_batch_size,
        )

    elif args.command == "ask":
        question = " ".join(args.question).strip()

        if not question:
            question = input("Question: ").strip()

        command_ask(question)

    elif args.command == "eval":
        command_eval()

    elif args.command == "logs":
        command_logs()

    elif args.command == "ui":
        command_ui(
            host=args.host,
            port=args.port,
            share=args.share,
            inline=args.inline,
        )

    else:
        parser.print_help()


if __name__ == "__main__":
    main()

