"""Runtime configuration and shared services for Evidence-Verified GraphRAG."""

from dotenv import load_dotenv
load_dotenv()

from google import genai
from google.genai import types

from pathlib import Path
from typing import Any, Literal
from collections import Counter, defaultdict
from functools import lru_cache

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda

import hashlib
import html
import json
import math
import os
import re
import shutil
import time
import traceback
import unicodedata
import warnings

import fitz
import gradio as gr
import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch

from pydantic import BaseModel, Field
from pyvis.network import Network
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec


warnings.filterwarnings("ignore")


# ============================================================
# Secrets
# ============================================================

def _get_secret(name: str) -> str:
    """Read a secret from environment variables or Colab Secrets."""

    value = os.getenv(name)

    if value:
        return value

    try:
        from google.colab import userdata  # type: ignore
        value = userdata.get(name)
    except Exception:
        value = None

    if not value:
        raise RuntimeError(
            f"{name} was not found. "
            f"Set it as an environment variable or add it to Colab Secrets."
        )

    return value


# ============================================================
# Runtime mode
# ============================================================

IS_CI = os.getenv("CI", "").lower() == "true"

OFFLINE_MODE = os.getenv(
    "EVIDENCE_GRAPHRAG_OFFLINE",
    ""
).lower() in {
    "1",
    "true",
    "yes",
}


# ============================================================
# Gemini
# ============================================================

GEMINI_API_KEY = _get_secret("GEMINI_API_KEY")

gemini_client = genai.Client(
    api_key=GEMINI_API_KEY,
    http_options=types.HttpOptions(
        retry_options=types.HttpRetryOptions(
            attempts=3,
            initial_delay=2,
            max_delay=8,
            http_status_codes=[
                429,
                500,
                502,
                503,
                504,
            ],
        )
    ),
)

GRAPH_MODEL = "gemini-3.1-flash-lite"
ANSWER_MODEL = GRAPH_MODEL

print("Gemini configured.")
print("Model:", GRAPH_MODEL)


# ============================================================
# Project directories
# ============================================================

def _resolve_base_dir() -> Path:
    """
    Resolve a portable writable base directory.

    Priority:
    1. EVIDENCE_GRAPHRAG_BASE_DIR
    2. Current working directory

    Works across:
    - Windows
    - Docker
    - GitHub Actions
    - Linux
    - Google Colab
    """

    configured_dir = os.getenv(
        "EVIDENCE_GRAPHRAG_BASE_DIR"
    )

    if configured_dir:
        return Path(
            configured_dir
        ).expanduser().resolve()

    return Path.cwd().resolve()


BASE_DIR = _resolve_base_dir()

DATA_DIR = BASE_DIR / "data"
USER_PDF_DIR = BASE_DIR / "user_papers"
OUTPUT_DIR = BASE_DIR / "outputs"
GRAPH_DIR = BASE_DIR / "graphs"

for folder in [
    BASE_DIR,
    DATA_DIR,
    USER_PDF_DIR,
    OUTPUT_DIR,
    GRAPH_DIR,
]:
    folder.mkdir(
        parents=True,
        exist_ok=True,
    )


# ============================================================
# Device
# ============================================================

device = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("Project folder:", BASE_DIR)
print("Embedding device:", device)


# ============================================================
# Runtime state
# ============================================================

papers_metadata: list[dict] = []
research_chunks: list[dict] = []

reference_start_pages: dict[
    str,
    int | None
] = {}

chunk_embeddings = np.empty(
    (0, 0),
    dtype=np.float32,
)

bm25_index = None


all_paper_graphs: list[dict] = []
graph_extraction_failures: list[dict] = []

research_graph = nx.MultiDiGraph()


graph_node_ids: list[str] = []
graph_node_texts: list[str] = []

graph_node_embeddings = np.empty(
    (0, 0),
    dtype=np.float32,
)


entity_graph_node_ids: list[str] = []

entity_graph_node_embeddings = np.empty(
    (0, 0),
    dtype=np.float32,
)


fast_paper_ids: list[str] = []

fast_paper_position: dict[
    str,
    int
] = {}


entity_direct_paper_matrix = np.empty(
    (0, 0),
    dtype=np.float32,
)

entity_neighbour_paper_matrix = np.empty(
    (0, 0),
    dtype=np.float32,
)


INDEX_READY = False

ACTIVE_RETRIEVER_NAME = "Not indexed"

CURRENT_COLLECTION_NAME = "None"

LAST_INDEXING_SECONDS = 0.0

LIVE_QUERY_HISTORY: list[dict] = []


print("Runtime state initialised.")


# ============================================================
# Embedding model
# ============================================================

EMBEDDING_MODEL_NAME = (
    "sentence-transformers/"
    "all-MiniLM-L6-v2"
)

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL_NAME,
    device=device,
)

print(
    "Embedding model loaded:",
    EMBEDDING_MODEL_NAME,
)


# ============================================================
# Pinecone configuration
# ============================================================

PINECONE_API_KEY = _get_secret(
    "PINECONE_API_KEY"
)

PINECONE_INDEX_NAME = (
    "evidence-graphrag"
)

PINECONE_DIMENSION = 384

PINECONE_METRIC = "cosine"


pc = None
pinecone_index = None


# ============================================================
# Pinecone initialization
# ============================================================

if IS_CI or OFFLINE_MODE:

    print(
        "CI/offline mode detected. "
        "Skipping Pinecone network initialization."
    )

else:

    pc = Pinecone(
        api_key=PINECONE_API_KEY
    )

    print(
        "Pinecone client initialized."
    )

    if not pc.has_index(
        PINECONE_INDEX_NAME
    ):

        print(
            "Creating Pinecone index..."
        )

        pc.create_index(
            name=PINECONE_INDEX_NAME,
            vector_type="dense",
            dimension=PINECONE_DIMENSION,
            metric=PINECONE_METRIC,
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1",
            ),
            deletion_protection="disabled",
            tags={
                "project":
                    "evidence-verified-graphrag",
                "environment":
                    "development",
            },
        )

        while not pc.describe_index(
            PINECONE_INDEX_NAME
        ).status["ready"]:

            time.sleep(1)

    print(
        "Pinecone index ready."
    )

    pinecone_index = pc.Index(
        PINECONE_INDEX_NAME
    )

    print(
        "Connected to:",
        PINECONE_INDEX_NAME,
    )


# ============================================================
# Pinecone namespace helper
# ============================================================

def pinecone_namespace(
    collection_name: str
) -> str:
    """
    Build a short deterministic Pinecone namespace.

    A SHA1 suffix reduces collisions when long
    collection names share the same prefix.
    """

    raw_name = (
        str(collection_name).strip()
        or "default"
    )

    cleaned = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "-",
        raw_name.lower(),
    ).strip("-_")

    digest = hashlib.sha1(
        raw_name.encode("utf-8")
    ).hexdigest()[:10]

    prefix = (
        cleaned[:40]
        or "collection"
    )

    return (
        f"{prefix}-{digest}"
    )[:60]


# ============================================================
# Pinecone upsert
# ============================================================

def upsert_chunks_to_pinecone(
    chunks: list[dict],
    embeddings: np.ndarray,
    namespace: str,
    batch_size: int = 100,
) -> int:

    if pinecone_index is None:
        raise RuntimeError(
            "Pinecone is unavailable in CI/offline mode."
        )

    if len(chunks) != len(
        embeddings
    ):
        raise ValueError(
            "Chunk count and embedding count "
            "do not match."
        )

    vectors = []

    for index, (
        chunk,
        embedding,
    ) in enumerate(
        zip(
            chunks,
            embeddings,
        )
    ):

        vector_id = chunk[
            "chunk_id"
        ]

        metadata = {
            "chunk_index": index,
            "paper_id":
                chunk["paper_id"],
            "filename":
                chunk.get(
                    "filename",
                    "",
                ),
            "title":
                chunk.get(
                    "title",
                    "",
                ),
            "page_number":
                int(
                    chunk[
                        "page_number"
                    ]
                ),
            "chunk_id":
                chunk[
                    "chunk_id"
                ],
            "text":
                chunk["text"],
        }

        vectors.append(
            {
                "id":
                    vector_id,
                "values":
                    embedding.tolist(),
                "metadata":
                    metadata,
            }
        )

    uploaded = 0

    for start in range(
        0,
        len(vectors),
        batch_size,
    ):

        batch = vectors[
            start:
            start + batch_size
        ]

        pinecone_index.upsert(
            vectors=batch,
            namespace=namespace,
        )

        uploaded += len(
            batch
        )

    return uploaded


# ============================================================
# Pinecone dense retrieval
# ============================================================

def pinecone_dense_search(
    query: str,
    namespace: str,
    top_k: int = 60,
) -> list[dict]:

    if pinecone_index is None:
        raise RuntimeError(
            "Pinecone is unavailable in CI/offline mode."
        )

    query_embedding = (
        embedding_model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
    )

    response = (
        pinecone_index.query(
            namespace=namespace,
            vector=
                query_embedding.tolist(),
            top_k=top_k,
            include_metadata=True,
            include_values=False,
        )
    )

    results = []

    for rank, match in enumerate(
        response.matches,
        start=1,
    ):

        metadata = (
            match.metadata
            or {}
        )

        results.append(
            {
                "id":
                    match.id,

                "score":
                    float(
                        match.score
                    ),

                "rank":
                    rank,

                "chunk_index":
                    int(
                        metadata[
                            "chunk_index"
                        ]
                    ),

                "metadata":
                    metadata,
            }
        )

    return results