"""Core PDF ingestion, retrieval, GraphRAG, verification, and Gradio handlers."""

from .settings import *  # shared runtime state/services from the original working notebook

def clean_pdf_text(text: str) -> str:
    text = text.replace("\u00ad", "")
    text = text.replace("\x00", " ")
    text = text.replace("\r", "\n")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def guess_paper_title(first_page_text: str, filename: str) -> str:
    lines = [
        re.sub(r"\s+", " ", line).strip()
        for line in first_page_text.splitlines()
        if line.strip()
    ]

    ignored_prefixes = (
        "abstract",
        "introduction",
        "arxiv",
        "doi",
        "copyright",
        "proceedings",
        "received",
        "accepted",
        "published",
        "keywords",
    )

    candidates = []

    for line in lines[:20]:
        word_count = len(line.split())

        if (
            4 <= word_count <= 30
            and 20 <= len(line) <= 220
            and not line.lower().startswith(ignored_prefixes)
            and not line.isdigit()
            and "@" not in line
        ):
            candidates.append(line)

    if candidates:
        return candidates[0]

    return filename.rsplit(".", 1)[0].replace("_", " ")

def create_word_chunks(
    text: str,
    chunk_size: int = 240,
    overlap: int = 45,
    minimum_chunk_size: int = 40
) -> list[str]:

    words = text.split()

    if not words:
        return []

    if overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size.")

    chunks = []
    step = chunk_size - overlap
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_words = words[start:end]

        if len(chunk_words) < minimum_chunk_size and chunks:
            chunks[-1] = chunks[-1] + " " + " ".join(chunk_words)
            break

        chunks.append(" ".join(chunk_words))

        if end >= len(words):
            break

        start += step

    return chunks

def process_pdf(
    pdf_path: Path,
    chunk_size: int = 240,
    overlap: int = 45
) -> dict[str, Any]:

    pdf_bytes = pdf_path.read_bytes()
    paper_id = hashlib.sha1(pdf_bytes).hexdigest()[:12]

    document = fitz.open(str(pdf_path))

    raw_pages = []
    cleaned_pages = []

    try:
        for page in document:
            raw_text = page.get_text("text")
            raw_pages.append(raw_text)
            cleaned_pages.append(clean_pdf_text(raw_text))
    finally:
        document.close()

    first_page_raw = raw_pages[0] if raw_pages else ""
    paper_title = guess_paper_title(first_page_raw, pdf_path.name)

    chunks = []
    empty_pages = 0

    for page_number, page_text in enumerate(cleaned_pages, start=1):
        if not page_text.strip():
            empty_pages += 1
            continue

        page_chunks = create_word_chunks(
            text=page_text,
            chunk_size=chunk_size,
            overlap=overlap
        )

        for page_chunk_number, chunk_text in enumerate(page_chunks, start=1):
            chunks.append(
                {
                    "chunk_id": (
                        f"{paper_id}_page_{page_number}_"
                        f"chunk_{page_chunk_number}"
                    ),
                    "paper_id": paper_id,
                    "title": paper_title,
                    "filename": pdf_path.name,
                    "page_number": page_number,
                    "page_chunk_number": page_chunk_number,
                    "text": chunk_text,
                    "word_count": len(chunk_text.split())
                }
            )

    return {
        "paper_id": paper_id,
        "title": paper_title,
        "filename": pdf_path.name,
        "page_count": len(cleaned_pages),
        "empty_page_count": empty_pages,
        "chunk_count": len(chunks),
        "chunks": chunks
    }

def build_research_corpus(
    pdf_directory: Path,
    chunk_size: int = 240,
    overlap: int = 45
) -> tuple[list[dict], list[dict]]:

    pdf_paths = sorted(pdf_directory.glob("*.pdf"))

    if not pdf_paths:
        raise FileNotFoundError(
            f"No PDF files were found inside {pdf_directory}"
        )

    papers = []
    all_chunks = []

    for index, pdf_path in enumerate(pdf_paths, start=1):
        print(f"Processing PDF {index}/{len(pdf_paths)}: {pdf_path.name}")

        result = process_pdf(
            pdf_path=pdf_path,
            chunk_size=chunk_size,
            overlap=overlap
        )

        papers.append(
            {
                "paper_id": result["paper_id"],
                "title": result["title"],
                "filename": result["filename"],
                "page_count": result["page_count"],
                "empty_page_count": result["empty_page_count"],
                "chunk_count": result["chunk_count"]
            }
        )

        all_chunks.extend(result["chunks"])

    if not all_chunks:
        raise RuntimeError(
            "The uploaded PDFs contained no extractable text."
        )

    return papers, all_chunks

def reference_likelihood(text: str) -> float:
    lower_text = text.lower().strip()
    beginning = lower_text[:350]
    score = 0.0

    if re.search(
        r"^\s*(references|bibliography|works cited)\b",
        beginning
    ):
        score += 0.90

    year_count = len(
        re.findall(r"\b(?:19|20)\d{2}[a-z]?\b", lower_text)
    )

    if year_count >= 3:
        score += 0.20
    if year_count >= 6:
        score += 0.20
    if year_count >= 10:
        score += 0.15

    if len(re.findall(r"\b(?:in\s+)?proceedings of\b", lower_text)) >= 1:
        score += 0.20

    if len(re.findall(r"\bpages?\s+\d+(?:\s*[–-]\s*\d+)?", lower_text)) >= 1:
        score += 0.12

    if lower_text.count("et al.") >= 2:
        score += 0.15

    if len(re.findall(r"(?:^|\s)\[\d+\]", lower_text)) >= 4:
        score += 0.15

    publication_terms = [
        "association for computational linguistics",
        "springer",
        "elsevier",
        "ieee",
        "acm",
        "transactions on",
        "journal of",
        "arxiv:",
        "doi:",
        "https://doi.org",
    ]

    publication_term_count = sum(
        lower_text.count(term)
        for term in publication_terms
    )

    if publication_term_count >= 2:
        score += 0.15
    if publication_term_count >= 4:
        score += 0.10

    if len(re.findall(r"https?://|www\.", lower_text)) >= 2:
        score += 0.10

    return min(1.0, score)

def find_reference_start_page(
    pdf_path: Path
) -> int | None:

    reference_headings = {
        "references",
        "bibliography",
        "works cited",
        "reference"
    }

    document = fitz.open(
        str(pdf_path)
    )

    try:
        total_pages = len(document)

        if total_pages == 0:
            return None

        # Only consider bibliography headings in
        # the later 55% of the paper.
        earliest_reference_page = max(
            1,
            math.floor(
                total_pages * 0.45
            )
        )

        for page_index, page in enumerate(
            document
        ):

            page_number = (
                page_index + 1
            )

            # Ignore early pages.
            if (
                page_number
                < earliest_reference_page
            ):
                continue

            lines = [
                re.sub(
                    r"\s+",
                    " ",
                    line
                ).strip()

                for line
                in page.get_text(
                    "text"
                ).splitlines()

                if line.strip()
            ]

            # A bibliography heading should normally
            # appear near the top of the page.
            for line_position, line in enumerate(
                lines[:12]
            ):

                normalized = (
                    line
                    .lower()
                    .strip()
                )

                normalized = re.sub(
                    (
                        r"^(?:"
                        r"\d+(?:\.\d+)*"
                        r"|[ivxlcdm]+"
                        r")[\.\s:-]*"
                    ),
                    "",
                    normalized,
                    flags=re.IGNORECASE
                ).strip()

                if (
                    normalized
                    in reference_headings
                ):
                    print(
                        f"Reference section detected "
                        f"in {pdf_path.name} "
                        f"at page {page_number}"
                    )

                    return page_number

        return None

    finally:
        document.close()

def structural_reference_score(chunk: dict) -> float:
    """
    Determine whether a chunk belongs to the paper's References section.

    Uses the detected document structure first, then falls back
    to conservative textual heuristics.
    """

    filename = chunk["filename"]
    page_number = chunk["page_number"]
    text = chunk["text"]

    start_page = reference_start_pages.get(filename)

    # ============================================================
    # Case 1: A References/Bibliography heading was detected
    # ============================================================

    if start_page is not None:

        # Pages before the bibliography start are normal evidence.
        if page_number < start_page:
            return 0.0

        # Pages after the bibliography start are reference material.
        if page_number > start_page:
            return 1.0

        # On the bibliography start page, the section may begin
        # halfway down the page.
        heading_found = re.search(
            r"\b(?:references|bibliography|works cited)\b",
            text[:500],
            flags=re.IGNORECASE
        )

        if heading_found:
            return 1.0

        # A chunk may begin after the heading and therefore not
        # contain the actual word "References".
        heuristic_score = reference_likelihood(text)

        if heuristic_score >= 0.80:
            return float(heuristic_score)

        return 0.0

    # ============================================================
    # Case 2: No explicit bibliography heading was detected
    # ============================================================

    heuristic_score = reference_likelihood(text)

    if heuristic_score >= 0.90:
        return float(heuristic_score)

    return 0.0

def tokenize_for_bm25(text: str) -> list[str]:
    return re.findall(
        r"[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*",
        text.lower()
    )


def min_max_normalize(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32)

    if scores.size == 0:
        return scores

    minimum = float(scores.min())
    maximum = float(scores.max())

    if maximum - minimum < 1e-10:
        return np.zeros_like(scores)

    return (scores - minimum) / (maximum - minimum)


def min_max_normalise(values: list[float]) -> np.ndarray:
    values_array = np.asarray(values, dtype=float)

    if len(values_array) == 0:
        return values_array

    minimum = values_array.min()
    maximum = values_array.max()

    if abs(maximum - minimum) < 1e-12:
        return np.ones_like(values_array)

    return (values_array - minimum) / (maximum - minimum)

def text_token_set(text: str) -> set[str]:
    return set(
        re.findall(
            r"[a-z0-9]+(?:-[a-z0-9]+)*",
            text.lower()
        )
    )


def text_jaccard_similarity(
    first_text: str,
    second_text: str
) -> float:

    first_tokens = text_token_set(first_text)
    second_tokens = text_token_set(second_text)

    if not first_tokens or not second_tokens:
        return 0.0

    return len(first_tokens & second_tokens) / len(
        first_tokens | second_tokens
    )

def improved_hybrid_search(
    query: str,
    top_k: int = 6,
    candidate_count: int = 60,
    rrf_k: int = 60,
    max_chunks_per_paper: int = 3,
    max_chunks_per_page: int = 2,
    duplicate_threshold: float = 0.72,
    reference_threshold: float = 0.80,
    include_references: bool = False
) -> list[dict]:

    # ============================================================
    # Validation
    # ============================================================

    if not query or not query.strip():
        raise ValueError(
            "The query cannot be empty."
        )

    if not research_chunks or bm25_index is None:
        raise RuntimeError(
            "No document collection has been indexed."
        )

    if not CURRENT_COLLECTION_NAME:
        raise RuntimeError(
            "No active collection is available."
        )

    candidate_count = min(
        candidate_count,
        len(research_chunks)
    )

    # ============================================================
    # 1. Pinecone dense retrieval
    # ============================================================

    namespace = pinecone_namespace(
        CURRENT_COLLECTION_NAME
    )

    dense_results = pinecone_dense_search(
        query=query,
        namespace=namespace,
        top_k=candidate_count
    )

    # ------------------------------------------------------------
    # Convert Pinecone results into:
    #
    # chunk_index -> raw similarity score
    # chunk_index -> rank
    #
    # We also ignore any invalid/stale chunk indexes defensively.
    # ------------------------------------------------------------

    dense_raw_lookup = {}
    dense_rank_lookup = {}

    for result in dense_results:

        chunk_index = int(
            result["chunk_index"]
        )

        if not (
            0 <= chunk_index < len(research_chunks)
        ):
            continue

        dense_raw_lookup[chunk_index] = float(
            result["score"]
        )

        dense_rank_lookup[chunk_index] = int(
            result["rank"]
        )

    # ============================================================
    # 2. Normalize Pinecone dense scores
    # ============================================================

    dense_normalized_lookup = {}

    if dense_raw_lookup:

        dense_indices = list(
            dense_raw_lookup.keys()
        )

        dense_values = np.asarray(
            [
                dense_raw_lookup[index]
                for index in dense_indices
            ],
            dtype=np.float32
        )

        dense_normalized_values = min_max_normalize(
            dense_values
        )

        dense_normalized_lookup = {
            chunk_index: float(score)
            for chunk_index, score in zip(
                dense_indices,
                dense_normalized_values
            )
        }

    # ============================================================
    # 3. BM25 lexical retrieval
    # ============================================================

    bm25_raw = np.asarray(
        bm25_index.get_scores(
            tokenize_for_bm25(query)
        ),
        dtype=np.float32
    )

    bm25_normalized = min_max_normalize(
        bm25_raw
    )

    bm25_order = np.argsort(
        bm25_raw
    )[::-1]

    bm25_rank_lookup = {
        int(chunk_index): rank
        for rank, chunk_index in enumerate(
            bm25_order[:candidate_count],
            start=1
        )
    }

    # ============================================================
    # 4. Candidate union
    #
    # Candidate pool contains chunks found by:
    # - Pinecone dense search
    # - BM25 lexical search
    # ============================================================

    candidate_indices = (
        set(dense_rank_lookup.keys())
        |
        set(bm25_rank_lookup.keys())
    )

    if not candidate_indices:
        return []

    candidates = []

    # ============================================================
    # 5. Reciprocal Rank Fusion
    # ============================================================

    for chunk_index in candidate_indices:

        dense_rank = dense_rank_lookup.get(
            chunk_index
        )

        bm25_rank = bm25_rank_lookup.get(
            chunk_index
        )

        rrf_raw = 0.0

        if dense_rank is not None:
            rrf_raw += (
                1.0
                / (rrf_k + dense_rank)
            )

        if bm25_rank is not None:
            rrf_raw += (
                1.0
                / (rrf_k + bm25_rank)
            )

        candidates.append(
            {
                "index": chunk_index,
                "dense_rank": dense_rank,
                "bm25_rank": bm25_rank,
                "rrf_raw": float(rrf_raw)
            }
        )

    # ============================================================
    # 6. Normalize RRF
    # ============================================================

    normalized_rrf = min_max_normalize(
        np.asarray(
            [
                candidate["rrf_raw"]
                for candidate in candidates
            ],
            dtype=np.float32
        )
    )

    # ============================================================
    # 7. Hybrid scoring
    #
    # Keep your existing weights:
    #
    # 50% Dense semantic retrieval
    # 30% BM25 lexical retrieval
    # 20% Reciprocal Rank Fusion
    # ============================================================

    for candidate, rrf_score in zip(
        candidates,
        normalized_rrf
    ):

        chunk_index = candidate["index"]

        chunk = research_chunks[
            chunk_index
        ]

        reference_score = (
            structural_reference_score(
                chunk
            )
        )

        dense_score = (
            dense_normalized_lookup.get(
                chunk_index,
                0.0
            )
        )

        bm25_score = float(
            bm25_normalized[
                chunk_index
            ]
        )

        base_score = (
            0.50 * dense_score
            + 0.30 * bm25_score
            + 0.20 * float(rrf_score)
        )

        # --------------------------------------------------------
        # Penalize bibliography/reference-heavy chunks
        # --------------------------------------------------------

        if include_references:
            final_score = base_score
        else:
            final_score = (
                base_score
                - 0.80 * reference_score
            )

        candidate.update(
            {
                "dense_score": float(
                    dense_score
                ),
                "bm25_score": float(
                    bm25_score
                ),
                "rrf_score": float(
                    rrf_score
                ),
                "reference_likelihood": float(
                    reference_score
                ),
                "final_score": float(
                    final_score
                )
            }
        )

    # ============================================================
    # 8. Rank candidates
    # ============================================================

    candidates.sort(
        key=lambda item: item[
            "final_score"
        ],
        reverse=True
    )

    # ============================================================
    # 9. Diversity + reference + duplicate filtering
    # ============================================================

    selected_results = []

    paper_counts = {}
    page_counts = {}

    for candidate in candidates:

        chunk_index = candidate[
            "index"
        ]

        chunk = research_chunks[
            chunk_index
        ]

        paper_id = chunk[
            "paper_id"
        ]

        page_key = (
            paper_id,
            chunk["page_number"]
        )

        # --------------------------------------------------------
        # Remove strong bibliography/reference chunks
        # --------------------------------------------------------

        if (
            not include_references
            and candidate[
                "reference_likelihood"
            ] >= reference_threshold
        ):
            continue

        # --------------------------------------------------------
        # Limit dominance by one paper
        # --------------------------------------------------------

        if (
            paper_counts.get(
                paper_id,
                0
            )
            >= max_chunks_per_paper
        ):
            continue

        # --------------------------------------------------------
        # Limit dominance by one page
        # --------------------------------------------------------

        if (
            page_counts.get(
                page_key,
                0
            )
            >= max_chunks_per_page
        ):
            continue

        # --------------------------------------------------------
        # Near-duplicate filtering
        # --------------------------------------------------------

        duplicate_found = any(
            text_jaccard_similarity(
                chunk["text"],
                selected["text"]
            )
            >= duplicate_threshold

            for selected
            in selected_results
        )

        if duplicate_found:
            continue

        # --------------------------------------------------------
        # Add final evidence result
        # --------------------------------------------------------

        selected_results.append(
            {
                **chunk,

                "citation_id": (
                    f"C{len(selected_results) + 1}"
                ),

                "hybrid_score": float(
                    candidate[
                        "final_score"
                    ]
                ),

                "dense_score": float(
                    candidate[
                        "dense_score"
                    ]
                ),

                "bm25_score": float(
                    candidate[
                        "bm25_score"
                    ]
                ),

                "rrf_score": float(
                    candidate[
                        "rrf_score"
                    ]
                ),

                "dense_rank": candidate[
                    "dense_rank"
                ],

                "bm25_rank": candidate[
                    "bm25_rank"
                ],

                "reference_likelihood": float(
                    candidate[
                        "reference_likelihood"
                    ]
                ),

                "dense_backend": "Pinecone",

                "pinecone_namespace": namespace
            }
        )

        # --------------------------------------------------------
        # Update diversity counters
        # --------------------------------------------------------

        paper_counts[
            paper_id
        ] = (
            paper_counts.get(
                paper_id,
                0
            )
            + 1
        )

        page_counts[
            page_key
        ] = (
            page_counts.get(
                page_key,
                0
            )
            + 1
        )

        if (
            len(selected_results)
            >= top_k
        ):
            break

    return selected_results

EntityType = Literal[
    "method",
    "model",
    "framework",
    "dataset",
    "metric",
    "task",
    "concept"
]


class ResearchEntity(BaseModel):
    name: str
    entity_type: EntityType
    description: str
    evidence_pages: list[int]


class ResearchRelation(BaseModel):
    source: str
    relation: str
    target: str
    evidence_page: int


class PaperGraphExtraction(BaseModel):
    paper_title: str
    paper_summary: str
    entities: list[ResearchEntity]
    relations: list[ResearchRelation]

GRAPH_SECTION_KEYWORDS = {
    "abstract",
    "introduction",
    "method",
    "methodology",
    "approach",
    "framework",
    "architecture",
    "pipeline",
    "dataset",
    "benchmark",
    "evaluation",
    "experiment",
    "metric",
    "result",
    "contribution",
    "retrieval",
    "generation",
    "verification",
    "model"
}


def graph_chunk_importance(chunk: dict) -> float:
    text_lower = chunk["text"].lower()
    score = 0.0

    if chunk["page_number"] == 1:
        score += 5.0
    elif chunk["page_number"] <= 3:
        score += 2.0

    score += sum(
        1.0
        for keyword in GRAPH_SECTION_KEYWORDS
        if keyword in text_lower
    )

    capitalised_phrases = re.findall(
        r"\b[A-Z][A-Za-z0-9\-]+"
        r"(?:\s+[A-Z][A-Za-z0-9\-]+){1,4}\b",
        chunk["text"]
    )

    score += min(len(capitalised_phrases), 8) * 0.15

    return score

def build_paper_graph_context(
    paper: dict,
    maximum_chunks: int = 12,
    maximum_characters: int = 24000
) -> str:

    paper_chunks = [
        chunk
        for chunk in research_chunks
        if (
            chunk["paper_id"] == paper["paper_id"]
            and structural_reference_score(chunk) < 0.80
        )
    ]

    if not paper_chunks:
        return ""

    early_chunks = sorted(
        paper_chunks,
        key=lambda chunk: (
            chunk["page_number"],
            chunk["page_chunk_number"]
        )
    )[:4]

    ranked_chunks = sorted(
        paper_chunks,
        key=graph_chunk_importance,
        reverse=True
    )

    selected = []
    selected_ids = set()

    for chunk in early_chunks + ranked_chunks:
        if chunk["chunk_id"] in selected_ids:
            continue

        selected.append(chunk)
        selected_ids.add(chunk["chunk_id"])

        if len(selected) >= maximum_chunks:
            break

    selected.sort(
        key=lambda chunk: (
            chunk["page_number"],
            chunk["page_chunk_number"]
        )
    )

    context_parts = []
    current_length = 0

    for chunk in selected:
        section = (
            f"[Page {chunk['page_number']} | "
            f"Chunk {chunk['chunk_id']}]\n"
            f"{chunk['text']}"
        )

        if current_length + len(section) > maximum_characters:
            break

        context_parts.append(section)
        current_length += len(section)

    return "\n\n".join(context_parts)

def extract_paper_knowledge_graph(
    paper: dict
) -> PaperGraphExtraction:

    paper_context = build_paper_graph_context(paper)

    if not paper_context.strip():
        raise ValueError(
            f"No usable text was found for {paper['filename']}."
        )

    extraction_prompt = (
        f"Filename: {paper['filename']}\n"
        f"Existing title: {paper['title']}\n\n"
        f"Selected paper evidence:\n"
        f"{paper_context}"
    )

    response = gemini_client.models.generate_content(
        model=GRAPH_MODEL,
        contents=extraction_prompt,
        config={
            "system_instruction": (
                "Extract a grounded research knowledge graph from the "
                "supplied scientific-paper text. Use only explicitly "
                "supported information. Do not invent methods, datasets, "
                "results, metrics or relationships. Use canonical entity "
                "names. Return at most 25 entities and 35 relationships."
            ),
            "temperature": 0,
            "max_output_tokens": 12000,
            "response_mime_type": "application/json",
            "response_json_schema": (
                PaperGraphExtraction.model_json_schema()
            )
        }
    )

    if not response.text:
        raise RuntimeError(
            f"No graph was returned for {paper['filename']}."
        )

    finish_reason = (
        response.candidates[0].finish_reason
        if response.candidates
        else None
    )

    if "MAX_TOKENS" in str(finish_reason):
        raise RuntimeError(
            "Gemini stopped because the output-token limit was reached."
        )

    return PaperGraphExtraction.model_validate_json(response.text)

def normalize_graph_name(name: str) -> str:
    normalized = unicodedata.normalize("NFKC", name)
    normalized = normalized.lower().strip()
    normalized = re.sub(r"[^a-z0-9]+", "_", normalized)
    normalized = re.sub(r"_+", "_", normalized)
    return normalized.strip("_")

def build_networkx_graph(
    paper_graph_records: list[dict]
) -> nx.MultiDiGraph:

    graph = nx.MultiDiGraph()

    for paper_record in paper_graph_records:
        paper_id = paper_record["paper_id"]
        graph_data = paper_record["graph"]
        paper_title = graph_data["paper_title"]
        paper_node_id = f"paper::{paper_id}"

        graph.add_node(
            paper_node_id,
            label=paper_title,
            node_type="paper",
            description=graph_data["paper_summary"],
            filename=paper_record["filename"]
        )

        entity_lookup = {}

        for entity in graph_data["entities"]:
            entity_name = entity["name"]
            entity_type = entity["entity_type"]
            normalized_name = normalize_graph_name(entity_name)
            entity_node_id = f"{entity_type}::{normalized_name}"

            entity_lookup[normalized_name] = entity_node_id

            if not graph.has_node(entity_node_id):
                graph.add_node(
                    entity_node_id,
                    label=entity_name,
                    node_type=entity_type,
                    description=entity["description"],
                    evidence_pages=entity["evidence_pages"]
                )

            graph.add_edge(
                paper_node_id,
                entity_node_id,
                relation="mentions",
                evidence_page=(
                    entity["evidence_pages"][0]
                    if entity["evidence_pages"]
                    else None
                ),
                paper_id=paper_id
            )

        for relation in graph_data["relations"]:
            source_name = normalize_graph_name(relation["source"])
            target_name = normalize_graph_name(relation["target"])

            source_node = (
                paper_node_id
                if source_name == normalize_graph_name(paper_title)
                else entity_lookup.get(source_name)
            )

            target_node = (
                paper_node_id
                if target_name == normalize_graph_name(paper_title)
                else entity_lookup.get(target_name)
            )

            if source_node is None:
                source_node = f"concept::{source_name}"
                if not graph.has_node(source_node):
                    graph.add_node(
                        source_node,
                        label=relation["source"],
                        node_type="concept",
                        description=(
                            "Entity identified from an extracted relation."
                        )
                    )

            if target_node is None:
                target_node = f"concept::{target_name}"
                if not graph.has_node(target_node):
                    graph.add_node(
                        target_node,
                        label=relation["target"],
                        node_type="concept",
                        description=(
                            "Entity identified from an extracted relation."
                        )
                    )

            graph.add_edge(
                source_node,
                target_node,
                relation=relation["relation"],
                evidence_page=relation["evidence_page"],
                paper_id=paper_id
            )

    return graph

def get_papers_connected_to_node(
    node_id: str
) -> set[str]:

    connected_paper_ids = set()
    node_data = research_graph.nodes[node_id]

    if node_data.get("node_type") == "paper":
        if node_id.startswith("paper::"):
            connected_paper_ids.add(
                node_id.split("paper::", 1)[1]
            )

    for source, _, _, edge_data in research_graph.in_edges(
        node_id,
        keys=True,
        data=True
    ):
        paper_id = edge_data.get("paper_id")

        if paper_id:
            connected_paper_ids.add(paper_id)

        if source.startswith("paper::"):
            connected_paper_ids.add(
                source.split("paper::", 1)[1]
            )

    for _, target, _, edge_data in research_graph.out_edges(
        node_id,
        keys=True,
        data=True
    ):
        paper_id = edge_data.get("paper_id")

        if paper_id:
            connected_paper_ids.add(paper_id)

        if target.startswith("paper::"):
            connected_paper_ids.add(
                target.split("paper::", 1)[1]
            )

    return connected_paper_ids

@lru_cache(maxsize=256)
def cached_graph_query_embedding(
    query: str
) -> np.ndarray:

    return embedding_model.encode(
        [query.strip()],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )[0]

def build_graph_retrieval_state() -> None:
    global graph_node_ids
    global graph_node_texts
    global graph_node_embeddings
    global entity_graph_node_ids
    global entity_graph_node_embeddings
    global fast_paper_ids
    global fast_paper_position
    global entity_direct_paper_matrix
    global entity_neighbour_paper_matrix

    graph_node_ids = []
    graph_node_texts = []

    for node_id, node_data in research_graph.nodes(data=True):
        label = node_data.get("label", node_id)
        node_type = node_data.get("node_type", "concept")
        description = node_data.get("description", "")

        graph_node_ids.append(node_id)
        graph_node_texts.append(
            f"{label}. Type: {node_type}. {description}"
        )

    embedding_dimension = int(
        embedding_model.get_sentence_embedding_dimension()
    )

    if graph_node_texts:
        graph_node_embeddings = embedding_model.encode(
            graph_node_texts,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype(np.float32)
    else:
        graph_node_embeddings = np.empty(
            (0, embedding_dimension),
            dtype=np.float32
        )

    entity_positions = [
        index
        for index, node_id in enumerate(graph_node_ids)
        if research_graph.nodes[node_id].get("node_type") != "paper"
    ]

    entity_graph_node_ids = [
        graph_node_ids[index]
        for index in entity_positions
    ]

    entity_graph_node_embeddings = (
        graph_node_embeddings[entity_positions]
        if entity_positions
        else np.empty(
            (0, embedding_dimension),
            dtype=np.float32
        )
    )

    fast_paper_ids = sorted(
        paper["paper_id"]
        for paper in papers_metadata
    )

    fast_paper_position = {
        paper_id: index
        for index, paper_id in enumerate(fast_paper_ids)
    }

    entity_direct_paper_matrix = np.zeros(
        (
            len(entity_graph_node_ids),
            len(fast_paper_ids)
        ),
        dtype=np.float32
    )

    entity_neighbour_paper_matrix = np.zeros(
        (
            len(entity_graph_node_ids),
            len(fast_paper_ids)
        ),
        dtype=np.float32
    )

    for entity_position, node_id in enumerate(
        entity_graph_node_ids
    ):
        direct_papers = get_papers_connected_to_node(node_id)

        for paper_id in direct_papers:
            if paper_id in fast_paper_position:
                entity_direct_paper_matrix[
                    entity_position,
                    fast_paper_position[paper_id]
                ] = 1.0

        neighbouring_nodes = set(
            research_graph.predecessors(node_id)
        ) | set(
            research_graph.successors(node_id)
        )

        neighbour_papers = set()

        for neighbour_id in neighbouring_nodes:
            neighbour_data = research_graph.nodes[neighbour_id]

            if neighbour_data.get("node_type") == "paper":
                continue

            neighbour_papers.update(
                get_papers_connected_to_node(neighbour_id)
            )

        for paper_id in neighbour_papers:
            if paper_id in fast_paper_position:
                entity_neighbour_paper_matrix[
                    entity_position,
                    fast_paper_position[paper_id]
                ] = 1.0

    cached_graph_query_embedding.cache_clear()

    print("Graph retrieval state prepared.")
    print("Entity nodes:", len(entity_graph_node_ids))

def calculate_graph_paper_scores_fast(
    query: str,
    top_graph_nodes: int = 10,
    neighbour_weight: float = 0.25
) -> tuple[dict[str, float], list[dict]]:

    if not entity_graph_node_ids:
        return {}, []

    query_embedding = cached_graph_query_embedding(query)

    similarity_scores = (
        entity_graph_node_embeddings
        @ query_embedding
    )

    selected_count = min(
        top_graph_nodes,
        len(similarity_scores)
    )

    if selected_count == 0:
        return {}, []

    if selected_count < len(similarity_scores):
        selected_indices = np.argpartition(
            similarity_scores,
            -selected_count
        )[-selected_count:]
    else:
        selected_indices = np.arange(
            len(similarity_scores)
        )

    selected_indices = selected_indices[
        np.argsort(
            similarity_scores[selected_indices]
        )[::-1]
    ]

    selected_similarities = np.clip(
        similarity_scores[selected_indices],
        0.0,
        None
    )

    ranks = np.arange(1, selected_count + 1)
    rank_discounts = 1.0 / np.log2(ranks + 1)
    entity_weights = selected_similarities * rank_discounts

    direct_scores = (
        entity_weights
        @ entity_direct_paper_matrix[selected_indices]
    )

    neighbour_scores = (
        entity_weights
        @ entity_neighbour_paper_matrix[selected_indices]
    )

    paper_score_array = (
        direct_scores
        + neighbour_weight * neighbour_scores
    )

    support_counts = (
        entity_direct_paper_matrix[selected_indices] > 0
    ).sum(axis=0)

    support_bonus = (
        1.0
        + np.minimum(
            np.maximum(support_counts - 1, 0),
            4
        ) * 0.05
    )

    paper_score_array = paper_score_array * support_bonus

    maximum_score = (
        float(paper_score_array.max())
        if paper_score_array.size
        else 0.0
    )

    if maximum_score > 0:
        paper_score_array = paper_score_array / maximum_score

    paper_scores = {
        paper_id: float(paper_score_array[position])
        for position, paper_id in enumerate(fast_paper_ids)
        if paper_score_array[position] > 0
    }

    seed_nodes = []

    for rank, entity_position in enumerate(
        selected_indices,
        start=1
    ):
        node_id = entity_graph_node_ids[int(entity_position)]
        node_data = research_graph.nodes[node_id]

        seed_nodes.append(
            {
                "node_id": node_id,
                "label": node_data.get("label", node_id),
                "node_type": node_data.get("node_type", "concept"),
                "similarity": float(
                    similarity_scores[entity_position]
                ),
                "rank": rank
            }
        )

    return paper_scores, seed_nodes

def diversity_aware_selection(
    candidates: list[dict],
    top_k: int,
    paper_penalty: float = 0.055,
    page_penalty: float = 0.015
) -> list[dict]:

    remaining = [
        candidate.copy()
        for candidate in candidates
    ]

    selected = []
    paper_counts = defaultdict(int)
    page_counts = defaultdict(int)

    while remaining and len(selected) < top_k:
        best_index = None
        best_adjusted_score = float("-inf")

        for index, candidate in enumerate(remaining):
            paper_id = candidate["paper_id"]
            page_key = (
                paper_id,
                candidate["page_number"]
            )

            adjusted_score = (
                candidate["graph_enhanced_score"]
                - paper_penalty * paper_counts[paper_id]
                - page_penalty * page_counts[page_key]
            )

            if adjusted_score > best_adjusted_score:
                best_adjusted_score = adjusted_score
                best_index = index

        selected_candidate = remaining.pop(best_index)
        selected_candidate["diversity_adjusted_score"] = float(
            best_adjusted_score
        )

        selected.append(selected_candidate)

        selected_paper_id = selected_candidate["paper_id"]
        selected_page_key = (
            selected_paper_id,
            selected_candidate["page_number"]
        )

        paper_counts[selected_paper_id] += 1
        page_counts[selected_page_key] += 1

    return selected


def calculate_fast_pool_size(top_k: int) -> int:
    return min(
        max(top_k * 2, 18),
        32
    )

def graph_enhanced_search_v21(
    query: str,
    top_k: int = 6,
    candidate_count: int = 80,
    graph_weight: float = 0.10,
    paper_penalty: float = 0.055,
    top_graph_nodes: int = 10
) -> list[dict]:

    hybrid_pool_size = calculate_fast_pool_size(top_k)

    hybrid_candidates = improved_hybrid_search(
        query=query,
        top_k=hybrid_pool_size,
        candidate_count=candidate_count,
        max_chunks_per_paper=7,
        max_chunks_per_page=3
    )

    if not hybrid_candidates:
        return []

    graph_paper_scores, graph_nodes = (
        calculate_graph_paper_scores_fast(
            query=query,
            top_graph_nodes=top_graph_nodes,
            neighbour_weight=0.25
        )
    )

    raw_hybrid_scores = [
        result["hybrid_score"]
        for result in hybrid_candidates
    ]

    normalised_hybrid_scores = min_max_normalise(
        raw_hybrid_scores
    )

    enriched_results = []

    for rank, (result, normalised_score) in enumerate(
        zip(hybrid_candidates, normalised_hybrid_scores),
        start=1
    ):
        rank_score = 1.0 / math.log2(rank + 1)

        combined_hybrid_score = (
            0.70 * float(normalised_score)
            + 0.30 * rank_score
        )

        graph_score = graph_paper_scores.get(
            result["paper_id"],
            0.0
        )

        final_score = (
            (1.0 - graph_weight) * combined_hybrid_score
            + graph_weight * graph_score
        )

        enriched_results.append(
            {
                **result,
                "original_hybrid_score": float(
                    result["hybrid_score"]
                ),
                "normalised_hybrid_score": float(
                    normalised_score
                ),
                "hybrid_rank_score": float(rank_score),
                "graph_score": float(graph_score),
                "graph_enhanced_score": float(final_score)
            }
        )

    enriched_results.sort(
        key=lambda result: result["graph_enhanced_score"],
        reverse=True
    )

    final_results = diversity_aware_selection(
        candidates=enriched_results,
        top_k=top_k,
        paper_penalty=paper_penalty,
        page_penalty=0.015
    )

    for index, result in enumerate(final_results, start=1):
        result["citation_id"] = f"C{index}"

    return final_results

class HybridGraphRetriever(BaseRetriever):
    """
    LangChain-compatible retriever that wraps the project's existing
    Pinecone + BM25 + GraphRAG V2.1 retrieval logic.

    LangChain orchestrates retrieval without replacing the custom
    ranking, graph scoring, diversity, or reference filtering.
    """

    top_k: int = 6
    candidate_count: int = 80
    graph_weight: float = 0.10
    paper_penalty: float = 0.055
    top_graph_nodes: int = 10

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager=None
    ) -> list[Document]:

        if not INDEX_READY:
            raise RuntimeError(
                "Upload and index PDF documents before retrieval."
            )

        results = graph_enhanced_search_v21(
            query=query,
            top_k=self.top_k,
            candidate_count=self.candidate_count,
            graph_weight=self.graph_weight,
            paper_penalty=self.paper_penalty,
            top_graph_nodes=self.top_graph_nodes
        )

        documents = []

        for result in results:
            metadata = {
                key: value
                for key, value in result.items()
                if key != "text"
            }

            documents.append(
                Document(
                    page_content=result["text"],
                    metadata=metadata
                )
            )

        return documents

langchain_retriever = HybridGraphRetriever(
    top_k=6,
    candidate_count=80,
    graph_weight=0.10,
    paper_penalty=0.055,
    top_graph_nodes=10
)


def langchain_documents_to_evidence(
    documents: list[Document]
) -> list[dict]:
    """
    Convert LangChain Documents back to the evidence-dict format used by
    the existing verification, citation, and Gradio presentation layers.
    """
    evidence = []

    for document in documents:
        evidence.append(
            {
                **document.metadata,
                "text": document.page_content
            }
        )

    return evidence


def retrieve_with_langchain(
    query: str,
    top_k: int = 6,
    candidate_count: int = 80,
    graph_weight: float = 0.10,
    paper_penalty: float = 0.055,
    top_graph_nodes: int = 10
) -> list[dict]:
    """
    Invoke the custom GraphRAG retriever through LangChain and return
    evidence in the project's native dictionary format.
    """
    retriever = HybridGraphRetriever(
        top_k=top_k,
        candidate_count=candidate_count,
        graph_weight=graph_weight,
        paper_penalty=paper_penalty,
        top_graph_nodes=top_graph_nodes
    )

    documents = retriever.invoke(query)

    return langchain_documents_to_evidence(
        documents
    )


print(
    "LangChain HybridGraphRetriever initialized. "
    "Gradio questions will use this retriever automatically."
)

QuestionType = Literal[
    "direct",
    "comparison",
    "synthesis"
]


class QuestionScopePlan(BaseModel):
    question_type: QuestionType
    requested_aspects: list[str] = Field(
        default_factory=list
    )
    named_items: list[str] = Field(
        default_factory=list
    )
    minimum_distinct_papers: int = Field(
        default=1,
        ge=1,
        le=5
    )
    explanation: str = ""


def fallback_question_scope(
    question: str
) -> QuestionScopePlan:

    question_lower = question.lower()

    comparison_terms = [
        "compare",
        "contrast",
        "difference",
        "versus",
        " vs ",
        "how do",
        "between"
    ]

    synthesis_terms = [
        "across the papers",
        "across these papers",
        "combine",
        "integrate",
        "overall",
        "synthesise",
        "synthesize"
    ]

    if any(
        term in question_lower
        for term in comparison_terms
    ):
        question_type = "comparison"
        minimum_papers = 2

    elif any(
        term in question_lower
        for term in synthesis_terms
    ):
        question_type = "synthesis"
        minimum_papers = 2

    else:
        question_type = "direct"
        minimum_papers = 1

    requested_aspects = [
        part.strip(" ?.")
        for part in re.split(
            r"\band\b|,|;",
            question,
            flags=re.IGNORECASE
        )
        if len(part.strip(" ?.")) >= 5
    ]

    return QuestionScopePlan(
        question_type=question_type,
        requested_aspects=(
            requested_aspects[:6]
            or [question.strip()]
        ),
        named_items=[],
        minimum_distinct_papers=minimum_papers,
        explanation=(
            "Fallback question analysis was used."
        )
    )


def analyse_question_scope(
    question: str
) -> QuestionScopePlan:

    try:
        response = (
            gemini_client.models.generate_content(
                model=ANSWER_MODEL,
                contents=(
                    "Analyse this research question:\n"
                    f"{question}"
                ),
                config={
                    "system_instruction": (
                        "Create a compact retrieval plan. "
                        "Classify the question as direct, "
                        "comparison, or synthesis. List every "
                        "aspect the final answer must address. "
                        "Extract explicitly named methods, "
                        "frameworks, datasets, models, or papers. "
                        "For a comparison, require at least two "
                        "distinct papers when available."
                    ),
                    "temperature": 0,
                    "max_output_tokens": 1500,
                    "response_mime_type": (
                        "application/json"
                    ),
                    "response_json_schema": (
                        QuestionScopePlan
                        .model_json_schema()
                    )
                }
            )
        )

        if not response.text:
            raise RuntimeError(
                "No question plan was returned."
            )

        plan = (
            QuestionScopePlan
            .model_validate_json(
                response.text
            )
        )

        if not plan.requested_aspects:
            plan.requested_aspects = [
                question.strip()
            ]

        if (
            plan.question_type
            in {"comparison", "synthesis"}
        ):
            plan.minimum_distinct_papers = max(
                2,
                plan.minimum_distinct_papers
            )

        return plan

    except Exception:
        return fallback_question_scope(
            question
        )

def match_named_items_to_papers(
    named_items: list[str],
    minimum_similarity: float = 0.28
) -> list[dict]:

    cleaned_items = [
        str(item).strip()
        for item in named_items
        if str(item).strip()
    ]

    if not cleaned_items or not papers_metadata:
        return []

    paper_search_texts = [
        (
            f"{paper.get('title', '')}. "
            f"{paper.get('filename', '')}"
        )
        for paper in papers_metadata
    ]

    item_embeddings = embedding_model.encode(
        cleaned_items,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    paper_embeddings = embedding_model.encode(
        paper_search_texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    similarity_matrix = (
        item_embeddings
        @ paper_embeddings.T
    )

    matches = []

    for item_index, item in enumerate(
        cleaned_items
    ):
        paper_index = int(
            np.argmax(
                similarity_matrix[item_index]
            )
        )

        similarity = float(
            similarity_matrix[
                item_index,
                paper_index
            ]
        )

        if similarity < minimum_similarity:
            continue

        paper = papers_metadata[
            paper_index
        ]

        matches.append(
            {
                "named_item": item,
                "paper_id": (
                    paper["paper_id"]
                ),
                "paper_title": (
                    paper["title"]
                ),
                "filename": (
                    paper["filename"]
                ),
                "similarity": similarity
            }
        )

    unique_matches = []
    seen_pairs = set()

    for match in matches:
        pair = (
            match["named_item"].lower(),
            match["paper_id"]
        )

        if pair in seen_pairs:
            continue

        seen_pairs.add(pair)
        unique_matches.append(match)

    return unique_matches


def result_base_score(
    result: dict
) -> float:

    return float(
        result.get(
            "graph_enhanced_score",
            result.get(
                "hybrid_score",
                0.0
            )
        )
    )

def adaptive_graph_search(
    question: str,
    question_plan: QuestionScopePlan,
    requested_top_k: int = 6
) -> tuple[list[dict], dict]:

    if question_plan.question_type == "direct":
        final_top_k = min(
            max(int(requested_top_k), 3),
            4
        )

    elif question_plan.question_type == "comparison":
        final_top_k = min(
            max(int(requested_top_k), 6),
            8
        )

    else:
        final_top_k = min(
            max(int(requested_top_k), 7),
            9
        )

    broad_pool_size = max(
        final_top_k * 3,
        18
    )

    broad_results = (
        retrieve_with_langchain(
            query=question,
            top_k=broad_pool_size,
            candidate_count=100,
            graph_weight=0.10,
            paper_penalty=0.065,
            top_graph_nodes=10
        )
    )

    target_matches = (
        match_named_items_to_papers(
            question_plan.named_items
        )
    )

    candidate_lookup = {}

    def add_candidate(
        result: dict,
        targeted_item: str = ""
    ) -> None:

        chunk_id = result["chunk_id"]

        if chunk_id not in candidate_lookup:
            candidate_lookup[chunk_id] = {
                **result,
                "_targeted_items": set(),
                "_selection_bonus": 0.0
            }

        if targeted_item:
            candidate_lookup[
                chunk_id
            ]["_targeted_items"].add(
                targeted_item
            )

            candidate_lookup[
                chunk_id
            ]["_selection_bonus"] += 0.12

    for result in broad_results:
        add_candidate(result)

    for match in target_matches:
        targeted_query = (
            f"{match['named_item']}. "
            f"{question}"
        )

        targeted_results = (
            retrieve_with_langchain(
                query=targeted_query,
                top_k=10,
                candidate_count=100,
                graph_weight=0.10,
                paper_penalty=0.045,
                top_graph_nodes=10
            )
        )

        for result in targeted_results:
            add_candidate(
                result,
                match["named_item"]
            )

    candidates = list(
        candidate_lookup.values()
    )

    for candidate in candidates:
        candidate[
            "_adaptive_score"
        ] = (
            result_base_score(candidate)
            + candidate[
                "_selection_bonus"
            ]
        )

    candidates.sort(
        key=lambda result: (
            result["_adaptive_score"]
        ),
        reverse=True
    )

    selected = []
    selected_chunk_ids = set()
    paper_counts = defaultdict(int)

    target_paper_ids = []

    for match in target_matches:
        if (
            match["paper_id"]
            not in target_paper_ids
        ):
            target_paper_ids.append(
                match["paper_id"]
            )

    # Reserve one evidence position for every
    # explicitly matched comparison target.
    for paper_id in target_paper_ids:
        paper_candidates = [
            candidate
            for candidate in candidates
            if (
                candidate["paper_id"]
                == paper_id
                and candidate["chunk_id"]
                not in selected_chunk_ids
            )
        ]

        if not paper_candidates:
            continue

        chosen = max(
            paper_candidates,
            key=lambda result: (
                result["_adaptive_score"]
            )
        )

        selected.append(chosen)
        selected_chunk_ids.add(
            chosen["chunk_id"]
        )
        paper_counts[paper_id] += 1

        if len(selected) >= final_top_k:
            break

    max_chunks_per_paper = (
        3
        if question_plan.question_type
        in {"comparison", "synthesis"}
        else final_top_k
    )

    # When no named target was matched, reserve
    # one result from distinct papers for
    # comparison/synthesis questions.
    if (
        question_plan.question_type
        in {"comparison", "synthesis"}
        and len(
            {
                result["paper_id"]
                for result in selected
            }
        )
        < question_plan.minimum_distinct_papers
    ):
        for candidate in candidates:
            if (
                candidate["chunk_id"]
                in selected_chunk_ids
            ):
                continue

            if candidate["paper_id"] in {
                result["paper_id"]
                for result in selected
            }:
                continue

            selected.append(candidate)
            selected_chunk_ids.add(
                candidate["chunk_id"]
            )
            paper_counts[
                candidate["paper_id"]
            ] += 1

            if (
                len(
                    {
                        result["paper_id"]
                        for result
                        in selected
                    }
                )
                >= question_plan
                .minimum_distinct_papers
            ):
                break

    for candidate in candidates:
        if len(selected) >= final_top_k:
            break

        if (
            candidate["chunk_id"]
            in selected_chunk_ids
        ):
            continue

        paper_id = candidate["paper_id"]

        if (
            paper_counts[paper_id]
            >= max_chunks_per_paper
        ):
            continue

        selected.append(candidate)
        selected_chunk_ids.add(
            candidate["chunk_id"]
        )
        paper_counts[paper_id] += 1

    selected.sort(
        key=lambda result: (
            result["_adaptive_score"]
        ),
        reverse=True
    )

    for index, result in enumerate(
        selected,
        start=1
    ):
        result["citation_id"] = f"C{index}"

        result["targeted_items"] = sorted(
            result.pop(
                "_targeted_items",
                set()
            )
        )

        result.pop(
            "_selection_bonus",
            None
        )

        result.pop(
            "_adaptive_score",
            None
        )

    retrieval_metadata = {
        "question_type": (
            question_plan.question_type
        ),
        "effective_top_k": final_top_k,
        "target_matches": target_matches,
        "distinct_retrieved_papers": len(
            {
                result["paper_id"]
                for result in selected
            }
        )
    }

    return selected, retrieval_metadata

class DraftClaim(BaseModel):
    claim: str
    citation_ids: list[str] = Field(
        default_factory=list
    )


class GroundedDraftAnswer(BaseModel):
    answer: str
    claims: list[DraftClaim]
    evidence_sufficient: bool
    insufficiency_reason: str = ""


VerificationStatus = Literal[
    "supported",
    "contradicted",
    "insufficient"
]


class VerifiedClaim(BaseModel):
    claim: str
    status: VerificationStatus
    citation_ids: list[str] = Field(
        default_factory=list
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0
    )
    explanation: str


class ClaimVerificationResult(BaseModel):
    claims: list[VerifiedClaim]


class AnswerCompletenessResult(BaseModel):
    complete: bool
    covered_aspects: list[str] = Field(
        default_factory=list
    )
    missing_aspects: list[str] = Field(
        default_factory=list
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0
    )
    explanation: str


class EvidenceAdequacyResult(BaseModel):
    directly_answerable: bool
    matched_aspects: list[str] = Field(
        default_factory=list
    )
    missing_aspects: list[str] = Field(
        default_factory=list
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0
    )
    explanation: str

def enrich_evidence_with_neighbours(
    evidence_results: list[dict],
    previous_chunks: int = 1,
    next_chunks: int = 2
) -> list[dict]:

    if not evidence_results:
        return []

    chunk_position = {
        chunk["chunk_id"]: index
        for index, chunk in enumerate(
            research_chunks
        )
    }

    enriched_results = []

    for result in evidence_results:
        current_position = chunk_position.get(
            result["chunk_id"]
        )

        if current_position is None:
            enriched_results.append(
                {
                    **result,
                    "context_text": result["text"],
                    "context_chunk_ids": [
                        result["chunk_id"]
                    ]
                }
            )
            continue

        current_paper_id = result["paper_id"]

        candidate_positions = range(
            max(
                0,
                current_position
                - previous_chunks
            ),
            min(
                len(research_chunks),
                current_position
                + next_chunks
                + 1
            )
        )

        neighbour_chunks = []

        for position in candidate_positions:
            chunk = research_chunks[position]

            if (
                chunk["paper_id"]
                != current_paper_id
            ):
                continue

            if (
                structural_reference_score(
                    chunk
                )
                >= 0.80
            ):
                continue

            neighbour_chunks.append(chunk)

        neighbour_chunks.sort(
            key=lambda chunk: (
                chunk["page_number"],
                chunk["page_chunk_number"]
            )
        )

        context_blocks = []

        for chunk in neighbour_chunks:
            context_blocks.append(
                (
                    f"[Neighbour chunk: "
                    f"{chunk['chunk_id']} | "
                    f"Page {chunk['page_number']}]\n"
                    f"{chunk['text']}"
                )
            )

        enriched_results.append(
            {
                **result,
                "context_text": (
                    "\n\n".join(
                        context_blocks
                    )
                    if context_blocks
                    else result["text"]
                ),
                "context_chunk_ids": [
                    chunk["chunk_id"]
                    for chunk in neighbour_chunks
                ]
            }
        )

    return enriched_results


def build_evidence_context(
    evidence_results: list[dict]
) -> str:

    context_parts = []

    for result in evidence_results:
        evidence_text = result.get(
            "context_text",
            result["text"]
        )

        context_parts.append(
            f"[{result['citation_id']}]\n"
            f"Paper: {result['title']}\n"
            f"Page: {result['page_number']}\n"
            f"Primary chunk: "
            f"{result['chunk_id']}\n"
            f"Context chunks: "
            f"{', '.join(result.get('context_chunk_ids', [result['chunk_id']]))}\n"
            f"Evidence:\n{evidence_text}"
        )

    return "\n\n".join(
        context_parts
    )

def generate_grounded_draft(
    question: str,
    question_plan: QuestionScopePlan,
    evidence_results: list[dict]
) -> GroundedDraftAnswer:

    if not evidence_results:
        raise RuntimeError(
            "No evidence was retrieved for the question."
        )

    evidence_context = build_evidence_context(
        evidence_results
    )

    plan_payload = {
        "question_type": (
            question_plan.question_type
        ),
        "requested_aspects": (
            question_plan.requested_aspects
        ),
        "named_items": (
            question_plan.named_items
        )
    }

    response = gemini_client.models.generate_content(
        model=ANSWER_MODEL,
        contents=(
            f"Research question:\n{question}\n\n"
            f"Answer plan:\n"
            f"{json.dumps(plan_payload, indent=2)}\n\n"
            f"Retrieved evidence:\n"
            f"{evidence_context}"
        ),
        config={
            "system_instruction": (
                "Answer only from the supplied scientific "
                "evidence. Address every requested aspect "
                "in the answer plan. For comparisons, "
                "describe every named item and explain the "
                "differences explicitly. Prefer evidence "
                "from the primary paper for each named "
                "method or framework. Every material "
                "factual statement must contain one or "
                "more inline citations such as [C1]. "
                "Separate the answer into atomic claims. "
                "If the evidence cannot address every "
                "required aspect, mark evidence as "
                "insufficient and explain what is missing."
            ),
            "temperature": 0.1,
            "max_output_tokens": 5000,
            "response_mime_type": (
                "application/json"
            ),
            "response_json_schema": (
                GroundedDraftAnswer
                .model_json_schema()
            )
        }
    )

    if not response.text:
        raise RuntimeError(
            "No grounded answer was returned."
        )

    return (
        GroundedDraftAnswer
        .model_validate_json(
            response.text
        )
    )

def evaluate_evidence_adequacy(
    question: str,
    question_plan: QuestionScopePlan,
    evidence_results: list[dict]
) -> EvidenceAdequacyResult:

    evidence_context = build_evidence_context(
        evidence_results
    )

    response = (
        gemini_client.models.generate_content(
            model=ANSWER_MODEL,
            contents=(
                f"Question:\n{question}\n\n"
                f"Required aspects:\n"
                f"{json.dumps(question_plan.requested_aspects)}"
                f"\n\nNamed items:\n"
                f"{json.dumps(question_plan.named_items)}"
                f"\n\nRetrieved evidence:\n"
                f"{evidence_context}"
            ),
            config={
                "system_instruction": (
                    "Judge whether the supplied evidence "
                    "directly contains enough information to "
                    "answer the question. Be strict about exact "
                    "numbers, model names, dates, domains and "
                    "requested list items. Do not treat the "
                    "absence of a term from a few retrieved "
                    "passages as evidence that the term does "
                    "not exist. Mark directly_answerable false "
                    "when any required aspect lacks explicit "
                    "support. For definitions split across page "
                    "or chunk boundaries, use the adjacent "
                    "context supplied under the same citation."
                ),
                "temperature": 0,
                "max_output_tokens": 1800,
                "response_mime_type": (
                    "application/json"
                ),
                "response_json_schema": (
                    EvidenceAdequacyResult
                    .model_json_schema()
                )
            }
        )
    )

    if not response.text:
        raise RuntimeError(
            "No evidence-adequacy result was returned."
        )

    return (
        EvidenceAdequacyResult
        .model_validate_json(
            response.text
        )
    )

def verify_draft_claims(
    draft: GroundedDraftAnswer,
    evidence_results: list[dict]
) -> ClaimVerificationResult:

    evidence_context = build_evidence_context(
        evidence_results
    )

    claims_text = "\n".join(
        (
            f"{index}. Claim: {claim.claim}\n"
            f"Originally cited: "
            f"{', '.join(claim.citation_ids) or 'None'}"
        )
        for index, claim in enumerate(
            draft.claims,
            start=1
        )
    )

    response = gemini_client.models.generate_content(
        model=ANSWER_MODEL,
        contents=(
            f"Claims to verify:\n{claims_text}\n\n"
            f"Available evidence:\n{evidence_context}"
        ),
        config={
            "system_instruction": (
                "Strictly verify every claim against only the supplied "
                "evidence. Mark supported only for direct support, "
                "contradicted for direct conflict, and insufficient "
                "otherwise. Do not accept a stronger claim than the "
                "evidence supports: for example, outperforming "
                "existing optimisation methods does not automatically "
                "mean outperforming every standard RAG model. "
                "A supported claim must have at least one valid "
                "citation ID. Return only genuine citation IDs."
            ),
            "temperature": 0,
            "max_output_tokens": 4000,
            "response_mime_type": "application/json",
            "response_json_schema": (
                ClaimVerificationResult.model_json_schema()
            )
        }
    )

    if not response.text:
        raise RuntimeError(
            "No claim-verification result was returned."
        )

    verification = (
        ClaimVerificationResult.model_validate_json(
            response.text
        )
    )

    valid_citation_ids = {
        result["citation_id"]
        for result in evidence_results
    }

    for claim in verification.claims:
        claim.citation_ids = [
            citation_id
            for citation_id in claim.citation_ids
            if citation_id in valid_citation_ids
        ]

    return verification

def evaluate_answer_completeness(
    question: str,
    question_plan: QuestionScopePlan,
    draft: GroundedDraftAnswer,
    verification: ClaimVerificationResult
) -> AnswerCompletenessResult:

    verified_claims_text = "\n".join(
        (
            f"- {claim.claim} "
            f"[{claim.status}]"
        )
        for claim in verification.claims
    )

    response = (
        gemini_client.models.generate_content(
            model=ANSWER_MODEL,
            contents=(
                f"Question:\n{question}\n\n"
                f"Required aspects:\n"
                f"{json.dumps(question_plan.requested_aspects)}"
                f"\n\nNamed items:\n"
                f"{json.dumps(question_plan.named_items)}"
                f"\n\nAnswer:\n{draft.answer}\n\n"
                f"Verified claims:\n"
                f"{verified_claims_text}"
            ),
            config={
                "system_instruction": (
                    "Evaluate answer completeness only. "
                    "Determine whether the answer explicitly "
                    "addresses every requested aspect of the "
                    "question. A claim-support score of 100% "
                    "does not imply completeness. For a list "
                    "question, every requested item must be "
                    "covered. For a comparison, every named "
                    "item and the actual comparison must be "
                    "present. Identify missing aspects "
                    "precisely."
                ),
                "temperature": 0,
                "max_output_tokens": 1800,
                "response_mime_type": (
                    "application/json"
                ),
                "response_json_schema": (
                    AnswerCompletenessResult
                    .model_json_schema()
                )
            }
        )
    )

    if not response.text:
        raise RuntimeError(
            "No completeness result was returned."
        )

    return (
        AnswerCompletenessResult
        .model_validate_json(
            response.text
        )
    )

def calculate_source_coverage(
    question_plan: QuestionScopePlan,
    evidence_results: list[dict],
    verification: ClaimVerificationResult,
    retrieval_metadata: dict
) -> dict:

    citation_to_result = {
        result["citation_id"]: result
        for result in evidence_results
    }

    cited_paper_ids = set()

    for claim in verification.claims:
        if claim.status != "supported":
            continue

        for citation_id in claim.citation_ids:
            result = citation_to_result.get(
                citation_id
            )

            if result:
                cited_paper_ids.add(
                    result["paper_id"]
                )

    target_matches = (
        retrieval_metadata.get(
            "target_matches",
            []
        )
    )

    required_target_paper_ids = {
        match["paper_id"]
        for match in target_matches
    }

    missing_target_paper_ids = (
        required_target_paper_ids
        - cited_paper_ids
    )

    paper_title_lookup = {
        paper["paper_id"]: paper["title"]
        for paper in papers_metadata
    }

    required_distinct_papers = (
        question_plan
        .minimum_distinct_papers
        if question_plan.question_type
        in {"comparison", "synthesis"}
        else 1
    )

    distinct_requirement_met = (
        len(cited_paper_ids)
        >= min(
            required_distinct_papers,
            max(
                1,
                len(
                    {
                        result["paper_id"]
                        for result
                        in evidence_results
                    }
                )
            )
        )
    )

    target_requirement_met = (
        not required_target_paper_ids
        or not missing_target_paper_ids
    )

    return {
        "coverage_sufficient": bool(
            distinct_requirement_met
            and target_requirement_met
        ),
        "required_distinct_papers": (
            required_distinct_papers
        ),
        "cited_distinct_papers": len(
            cited_paper_ids
        ),
        "cited_paper_titles": sorted(
            {
                paper_title_lookup.get(
                    paper_id,
                    paper_id
                )
                for paper_id
                in cited_paper_ids
            }
        ),
        "required_target_titles": sorted(
            {
                paper_title_lookup.get(
                    paper_id,
                    paper_id
                )
                for paper_id
                in required_target_paper_ids
            }
        ),
        "missing_target_titles": sorted(
            {
                paper_title_lookup.get(
                    paper_id,
                    paper_id
                )
                for paper_id
                in missing_target_paper_ids
            }
        )
    }

def revise_grounded_answer(
    question: str,
    question_plan: QuestionScopePlan,
    previous_draft: GroundedDraftAnswer,
    completeness: AnswerCompletenessResult,
    source_coverage: dict,
    evidence_results: list[dict]
) -> GroundedDraftAnswer:

    evidence_context = build_evidence_context(
        evidence_results
    )

    revision_requirements = {
        "missing_aspects": (
            completeness.missing_aspects
        ),
        "missing_source_titles": (
            source_coverage.get(
                "missing_target_titles",
                []
            )
        ),
        "required_aspects": (
            question_plan.requested_aspects
        ),
        "named_items": (
            question_plan.named_items
        )
    }

    response = (
        gemini_client.models.generate_content(
            model=ANSWER_MODEL,
            contents=(
                f"Question:\n{question}\n\n"
                f"Previous answer:\n"
                f"{previous_draft.answer}\n\n"
                f"Revision requirements:\n"
                f"{json.dumps(revision_requirements, indent=2)}"
                f"\n\nEvidence:\n"
                f"{evidence_context}"
            ),
            config={
                "system_instruction": (
                    "Rewrite the answer once so it is "
                    "complete and source-balanced. Cover "
                    "every missing aspect explicitly. "
                    "For comparisons, describe each named "
                    "method or framework using evidence "
                    "from its own primary paper when that "
                    "evidence is available, then compare "
                    "them directly. Do not add unsupported "
                    "information. Preserve inline citation "
                    "IDs exactly as [C1], [C2], and so on. "
                    "Return atomic claims."
                ),
                "temperature": 0,
                "max_output_tokens": 5000,
                "response_mime_type": (
                    "application/json"
                ),
                "response_json_schema": (
                    GroundedDraftAnswer
                    .model_json_schema()
                )
            }
        )
    )

    if not response.text:
        raise RuntimeError(
            "No revised answer was returned."
        )

    return (
        GroundedDraftAnswer
        .model_validate_json(
            response.text
        )
    )

def calculate_verification_statistics(
    verification: ClaimVerificationResult
) -> dict:

    total_claims = len(
        verification.claims
    )

    supported_claims = [
        claim
        for claim in verification.claims
        if claim.status == "supported"
    ]

    contradicted_claims = [
        claim
        for claim in verification.claims
        if claim.status == "contradicted"
    ]

    support_ratio = (
        len(supported_claims) / total_claims
        if total_claims
        else 0.0
    )

    average_supported_confidence = (
        sum(
            claim.confidence
            for claim in supported_claims
        ) / len(supported_claims)
        if supported_claims
        else 0.0
    )

    overall_confidence = (
        support_ratio
        * average_supported_confidence
    )

    high_confidence_contradiction = any(
        claim.confidence >= 0.75
        for claim in contradicted_claims
    )

    return {
        "support_ratio": float(
            support_ratio
        ),
        "overall_confidence": float(
            overall_confidence
        ),
        "high_confidence_contradiction": bool(
            high_confidence_contradiction
        )
    }


def answer_with_verification(
    question: str,
    top_k: int = 6
) -> dict:

    if not INDEX_READY:
        raise RuntimeError(
            "Upload and index PDF documents "
            "before asking questions."
        )

    question_plan = analyse_question_scope(
        question
    )

    (
        evidence_results,
        retrieval_metadata
    ) = adaptive_graph_search(
        question=question,
        question_plan=question_plan,
        requested_top_k=top_k
    )

    evidence_results = (
        enrich_evidence_with_neighbours(
            evidence_results=evidence_results,
            previous_chunks=1,
            next_chunks=2
        )
    )

    evidence_adequacy = (
        evaluate_evidence_adequacy(
            question=question,
            question_plan=question_plan,
            evidence_results=evidence_results
        )
    )

    if not evidence_adequacy.directly_answerable:
        completeness = (
            AnswerCompletenessResult(
                complete=False,
                covered_aspects=(
                    evidence_adequacy
                    .matched_aspects
                ),
                missing_aspects=(
                    evidence_adequacy
                    .missing_aspects
                ),
                confidence=(
                    evidence_adequacy
                    .confidence
                ),
                explanation=(
                    evidence_adequacy
                    .explanation
                )
            )
        )

        source_coverage = {
            "coverage_sufficient": False,
            "required_distinct_papers": (
                question_plan
                .minimum_distinct_papers
            ),
            "cited_distinct_papers": 0,
            "cited_paper_titles": [],
            "required_target_titles": [
                match["paper_title"]
                for match in retrieval_metadata.get(
                    "target_matches",
                    []
                )
            ],
            "missing_target_titles": []
        }

        insufficiency_claim = VerifiedClaim(
            claim=(
                "The retrieved evidence does not "
                "directly support every requested "
                "aspect of the question."
            ),
            status="insufficient",
            citation_ids=[],
            confidence=(
                evidence_adequacy.confidence
            ),
            explanation=(
                evidence_adequacy.explanation
            )
        )

        missing_text = (
            "; ".join(
                evidence_adequacy
                .missing_aspects
            )
            or evidence_adequacy.explanation
        )

        return {
            "question": question,
            "answer": (
                "The indexed papers do not provide "
                "enough directly relevant and verified "
                "evidence for a reliable answer."
                f"\n\nReason: {missing_text}"
            ),
            "draft_answer": "",
            "question_plan": question_plan,
            "retrieval_metadata": (
                retrieval_metadata
            ),
            "evidence_adequacy": (
                evidence_adequacy
            ),
            "completeness": completeness,
            "source_coverage": source_coverage,
            "revision_performed": False,
            "evidence_sufficient": False,
            "abstained": True,
            "overall_confidence": 0.0,
            "support_ratio": 0.0,
            "claims": [
                insufficiency_claim
            ],
            "retrieved_evidence": (
                evidence_results
            )
        }

    draft = generate_grounded_draft(
        question=question,
        question_plan=question_plan,
        evidence_results=evidence_results
    )

    verification = verify_draft_claims(
        draft=draft,
        evidence_results=evidence_results
    )

    completeness = (
        evaluate_answer_completeness(
            question=question,
            question_plan=question_plan,
            draft=draft,
            verification=verification
        )
    )

    source_coverage = (
        calculate_source_coverage(
            question_plan=question_plan,
            evidence_results=evidence_results,
            verification=verification,
            retrieval_metadata=(
                retrieval_metadata
            )
        )
    )

    revision_performed = False

    initial_stats = (
        calculate_verification_statistics(
            verification
        )
    )

    initial_quality_score = (
        0.50
        * initial_stats["support_ratio"]
        + 0.25
        * float(completeness.complete)
        + 0.25
        * float(
            source_coverage[
                "coverage_sufficient"
            ]
        )
    )

    if (
        not completeness.complete
        or not source_coverage[
            "coverage_sufficient"
        ]
    ):
        revised_draft = (
            revise_grounded_answer(
                question=question,
                question_plan=question_plan,
                previous_draft=draft,
                completeness=completeness,
                source_coverage=source_coverage,
                evidence_results=(
                    evidence_results
                )
            )
        )

        revised_verification = (
            verify_draft_claims(
                draft=revised_draft,
                evidence_results=(
                    evidence_results
                )
            )
        )

        revised_completeness = (
            evaluate_answer_completeness(
                question=question,
                question_plan=(
                    question_plan
                ),
                draft=revised_draft,
                verification=(
                    revised_verification
                )
            )
        )

        revised_source_coverage = (
            calculate_source_coverage(
                question_plan=(
                    question_plan
                ),
                evidence_results=(
                    evidence_results
                ),
                verification=(
                    revised_verification
                ),
                retrieval_metadata=(
                    retrieval_metadata
                )
            )
        )

        revised_stats = (
            calculate_verification_statistics(
                revised_verification
            )
        )

        revised_quality_score = (
            0.50
            * revised_stats["support_ratio"]
            + 0.25
            * float(
                revised_completeness.complete
            )
            + 0.25
            * float(
                revised_source_coverage[
                    "coverage_sufficient"
                ]
            )
        )

        if (
            revised_quality_score
            >= initial_quality_score
        ):
            draft = revised_draft
            verification = (
                revised_verification
            )
            completeness = (
                revised_completeness
            )
            source_coverage = (
                revised_source_coverage
            )
            revision_performed = True

    stats = (
        calculate_verification_statistics(
            verification
        )
    )

    evidence_sufficient = (
        draft.evidence_sufficient
        and stats["support_ratio"] >= 0.60
        and not stats[
            "high_confidence_contradiction"
        ]
        and completeness.complete
        and source_coverage[
            "coverage_sufficient"
        ]
    )

    abstained = not evidence_sufficient

    if abstained:
        final_answer = (
            "The indexed papers do not provide "
            "enough complete, source-balanced and "
            "verified evidence for a reliable answer."
        )

        reasons = []

        if completeness.missing_aspects:
            reasons.append(
                "Missing aspects: "
                + "; ".join(
                    completeness.missing_aspects
                )
            )

        if source_coverage[
            "missing_target_titles"
        ]:
            reasons.append(
                "Missing source coverage: "
                + "; ".join(
                    source_coverage[
                        "missing_target_titles"
                    ]
                )
            )

        if draft.insufficiency_reason:
            reasons.append(
                draft.insufficiency_reason
            )

        if reasons:
            final_answer += (
                "\n\nReason: "
                + " | ".join(reasons)
            )

    else:
        final_answer = draft.answer

    return {
        "question": question,
        "answer": final_answer,
        "draft_answer": draft.answer,
        "question_plan": question_plan,
        "retrieval_metadata": (
            retrieval_metadata
        ),
        "evidence_adequacy": (
            evidence_adequacy
        ),
        "completeness": completeness,
        "source_coverage": (
            source_coverage
        ),
        "revision_performed": (
            revision_performed
        ),
        "evidence_sufficient": (
            evidence_sufficient
        ),
        "abstained": abstained,
        "overall_confidence": stats[
            "overall_confidence"
        ],
        "support_ratio": stats[
            "support_ratio"
        ],
        "claims": verification.claims,
        "retrieved_evidence": (
            evidence_results
        )
    }


# LangChain orchestration wrapper for the complete verified QA pipeline.
# Gradio calls this runnable, while the existing evidence adequacy,
# generation, claim verification, completeness, revision and abstention
# logic remains unchanged.
verified_graphrag_chain = RunnableLambda(
    lambda inputs: answer_with_verification(
        question=str(inputs["question"]),
        top_k=int(inputs.get("top_k", 6))
    )
)

print("LangChain verified GraphRAG chain initialized.")

def index_pdf_directory(
    pdf_directory: Path,
    collection_name: str,
    graph_delay_seconds: int = 8,
    progress_callback=None
) -> dict:

    global papers_metadata
    global research_chunks
    global reference_start_pages
    global chunk_embeddings
    global bm25_index
    global all_paper_graphs
    global graph_extraction_failures
    global research_graph
    global INDEX_READY
    global ACTIVE_RETRIEVER_NAME
    global CURRENT_COLLECTION_NAME
    global LAST_INDEXING_SECONDS
    global retrieve_evidence

    INDEX_READY = False
    started = time.perf_counter()

    def report(value: float, description: str) -> None:
        print(description)
        if progress_callback is not None:
            progress_callback(value, desc=description)

    # ============================================================
    # 1/6 — PDF extraction and chunking
    # ============================================================

    report(
        0.05,
        "1/6 Extracting PDF text and creating chunks"
    )

    new_papers, new_chunks = build_research_corpus(
        pdf_directory=pdf_directory,
        chunk_size=240,
        overlap=45
    )

    papers_metadata = new_papers
    research_chunks = new_chunks

    if not research_chunks:
        raise ValueError(
            "No valid text chunks were created from the uploaded PDFs."
        )

    # ============================================================
    # 2/6 — Reference-section detection
    # ============================================================

    report(
        0.18,
        "2/6 Detecting reference sections"
    )

    reference_start_pages = {
        pdf_path.name: find_reference_start_page(pdf_path)
        for pdf_path in sorted(
            pdf_directory.glob("*.pdf")
        )
    }

    # ============================================================
    # 3/6 — Dense embeddings + Pinecone + BM25
    # ============================================================

    report(
        0.28,
        "3/6 Building embeddings, Pinecone vectors and BM25 index"
    )

    chunk_texts = [
        chunk["text"]
        for chunk in research_chunks
    ]

    # ------------------------------------------------------------
    # Create dense embeddings using Sentence Transformers
    # ------------------------------------------------------------

    chunk_embeddings = embedding_model.encode(
        chunk_texts,
        batch_size=32,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype(np.float32)

    # ------------------------------------------------------------
    # Upload dense vectors to Pinecone
    # ------------------------------------------------------------

    namespace = pinecone_namespace(
      collection_name
    )

    # Clear any vectors from a previous version
    # of the same collection before re-indexing.
    try:
        pinecone_index.delete(
            delete_all=True,
            namespace=namespace
        )

        print(
            f"Cleared previous Pinecone namespace: "
            f"{namespace}"
        )

    except Exception as error:
        print(
            f"Namespace cleanup notice: {error}"
        )

    print(
        f"Uploading {len(research_chunks)} vectors "
        f"to Pinecone namespace: {namespace}"
    )

    uploaded_vectors = upsert_chunks_to_pinecone(
        chunks=research_chunks,
        embeddings=chunk_embeddings,
        namespace=namespace
    )

    print(
        f"{uploaded_vectors} vectors uploaded to Pinecone."
    )

    # ------------------------------------------------------------
    # Build BM25 lexical index locally
    # ------------------------------------------------------------

    tokenized_corpus = [
        tokenize_for_bm25(chunk["text"])
        for chunk in research_chunks
    ]

    bm25_index = BM25Okapi(
        tokenized_corpus
    )

    # ============================================================
    # 4/6 — Knowledge graph extraction
    # ============================================================

    report(
        0.45,
        "4/6 Extracting the research knowledge graph"
    )

    all_paper_graphs = []
    graph_extraction_failures = []

    for index, paper in enumerate(
        papers_metadata,
        start=1
    ):

        try:
            extraction = extract_paper_knowledge_graph(
                paper
            )

            all_paper_graphs.append(
                {
                    "paper_id": paper["paper_id"],
                    "filename": paper["filename"],
                    "original_title": paper["title"],
                    "graph": extraction.model_dump()
                }
            )

        except Exception as error:

            graph_extraction_failures.append(
                {
                    "paper_id": paper["paper_id"],
                    "filename": paper["filename"],
                    "error": str(error)
                }
            )
            print(
                f"Graph extraction FAILED for "
                f"{paper['filename']}: {error}"
            )

        progress_value = (
            0.45
            + 0.30
            * index
            / len(papers_metadata)
        )

        report(
            progress_value,
            (
                f"4/6 Graph extraction "
                f"{index}/{len(papers_metadata)}"
            )
        )

        if (
            graph_delay_seconds > 0
            and index < len(papers_metadata)
        ):
            time.sleep(
                graph_delay_seconds
            )

    # ============================================================
    # 5/6 — Build NetworkX graph
    # ============================================================

    report(
        0.78,
        "5/6 Building the research knowledge graph"
    )

    research_graph = build_networkx_graph(
        all_paper_graphs
    )

    # ============================================================
    # 6/6 — GraphRAG retrieval state
    # ============================================================

    report(
        0.88,
        "6/6 Preparing GraphRAG V2.1 matrices"
    )

    build_graph_retrieval_state()

    # ============================================================
    # Activate retriever
    # ============================================================

    retrieve_evidence = retrieve_with_langchain

    ACTIVE_RETRIEVER_NAME = (
        "LangChain HybridGraphRetriever + GraphRAG V2.1 + Pinecone/BM25"
    )

    CURRENT_COLLECTION_NAME = collection_name

    LAST_INDEXING_SECONDS = (
        time.perf_counter()
        - started
    )

    # ============================================================
    # Save collection/index summary
    # ============================================================

    output_payload = {
        "collection_name": collection_name,
        "papers": papers_metadata,
        "pinecone_namespace": namespace,
        "pinecone_vectors_uploaded": uploaded_vectors,
        "graph_failures": graph_extraction_failures,
        "graph_nodes": research_graph.number_of_nodes(),
        "graph_edges": research_graph.number_of_edges(),
        "indexing_seconds": LAST_INDEXING_SECONDS
    }

    normalized_collection_name = normalize_graph_name(
        collection_name
    )

    collection_hash = hashlib.sha1(
        collection_name.encode("utf-8")
    ).hexdigest()[:8]

    safe_collection_name = (
        normalized_collection_name[:60]
        + "_"
        + collection_hash
    )

    output_file = (
        OUTPUT_DIR
        / f"{safe_collection_name}_index_summary.json"
    )

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output_payload,
            file,
            ensure_ascii=False,
            indent=2
        )

    INDEX_READY = True

    report(
        1.0,
        "Indexing complete"
    )

    return output_payload

def create_graph_plot(
    graph: nx.MultiDiGraph
) -> go.Figure:

    if graph.number_of_nodes() == 0:
        figure = go.Figure()

        figure.add_annotation(
            text=(
                "No graph nodes are available. "
                "Index PDF documents first."
            ),
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 18}
        )

        figure.update_layout(
            height=700,
            xaxis={"visible": False},
            yaxis={"visible": False}
        )

        return figure

    undirected_graph = nx.Graph()
    undirected_graph.add_nodes_from(graph.nodes())
    undirected_graph.add_edges_from(
        (source, target)
        for source, target in graph.edges()
    )

    node_count = max(
        undirected_graph.number_of_nodes(),
        1
    )

    layout_k = max(
        0.55,
        min(
            1.5,
            3.0 / math.sqrt(node_count)
        )
    )

    positions = nx.spring_layout(
        undirected_graph,
        seed=42,
        k=layout_k,
        iterations=120
    )

    edge_x = []
    edge_y = []

    for source, target in undirected_graph.edges():
        source_x, source_y = positions[source]
        target_x, target_y = positions[target]

        edge_x.extend([source_x, target_x, None])
        edge_y.extend([source_y, target_y, None])

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        mode="lines",
        hoverinfo="none",
        line={
            "width": 0.8,
            "color": "rgba(120, 130, 150, 0.38)"
        },
        name="Relationships"
    )

    node_type_order = [
        "paper",
        "method",
        "model",
        "framework",
        "dataset",
        "metric",
        "task",
        "concept"
    ]

    node_type_to_number = {
        node_type: index
        for index, node_type in enumerate(node_type_order)
    }

    node_x = []
    node_y = []
    node_labels = []
    node_hover = []
    node_sizes = []
    node_type_numbers = []

    for node_id, node_data in graph.nodes(data=True):
        x_position, y_position = positions[node_id]

        node_type = str(
            node_data.get(
                "node_type",
                "concept"
            )
        )

        label = str(
            node_data.get(
                "label",
                node_id
            )
        )

        description = str(
            node_data.get(
                "description",
                ""
            )
        )

        node_x.append(x_position)
        node_y.append(y_position)

        node_labels.append(
            label if node_type == "paper" else ""
        )

        node_hover.append(
            (
                f"<b>{html.escape(label)}</b>"
                f"<br>Type: {html.escape(node_type)}"
                f"<br>{html.escape(description)}"
            )
        )

        node_sizes.append(
            25 if node_type == "paper" else 14
        )

        node_type_numbers.append(
            node_type_to_number.get(
                node_type,
                len(node_type_order) - 1
            )
        )

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=node_labels,
        textposition="top center",
        hovertext=node_hover,
        hoverinfo="text",
        marker={
            "size": node_sizes,
            "color": node_type_numbers,
            "colorscale": "Turbo",
            "showscale": True,
            "colorbar": {
                "title": "Node type",
                "tickmode": "array",
                "tickvals": list(
                    range(len(node_type_order))
                ),
                "ticktext": [
                    node_type.title()
                    for node_type in node_type_order
                ],
                "len": 0.78
            },
            "line": {
                "width": 0.8,
                "color": "white"
            }
        },
        name="Entities"
    )

    figure = go.Figure(
        data=[
            edge_trace,
            node_trace
        ]
    )

    figure.update_layout(
        title=(
            "Research entity–relationship "
            "knowledge graph"
        ),
        height=720,
        showlegend=False,
        hovermode="closest",
        margin={
            "l": 10,
            "r": 10,
            "t": 55,
            "b": 10
        },
        xaxis={"visible": False},
        yaxis={"visible": False},
        plot_bgcolor="white",
        paper_bgcolor="white",
        dragmode="pan"
    )

    return figure

MAX_UPLOAD_PDFS = 8
MAX_TOTAL_UPLOAD_MB = 80


def clear_pdf_directory(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)

    for path in directory.iterdir():
        if path.is_file():
            path.unlink()
        elif path.is_dir():
            shutil.rmtree(path)


def copy_gradio_pdfs_to_user_directory(
    uploaded_files
) -> list[Path]:

    if not uploaded_files:
        raise ValueError(
            "Upload at least one PDF."
        )

    if len(uploaded_files) > MAX_UPLOAD_PDFS:
        raise ValueError(
            f"Upload no more than {MAX_UPLOAD_PDFS} PDFs."
        )

    clear_pdf_directory(USER_PDF_DIR)

    saved_paths = []
    total_bytes = 0

    for uploaded_file in uploaded_files:
        raw_path = getattr(
            uploaded_file,
            "name",
            uploaded_file
        )

        source_path = Path(str(raw_path))

        if source_path.suffix.lower() != ".pdf":
            raise ValueError(
                f"{source_path.name} is not a PDF."
            )

        total_bytes += source_path.stat().st_size

        safe_name = Path(source_path.name).name
        destination = USER_PDF_DIR / safe_name

        shutil.copy2(
            source_path,
            destination
        )

        saved_paths.append(destination)

    total_mb = total_bytes / (1024 * 1024)

    if total_mb > MAX_TOTAL_UPLOAD_MB:
        clear_pdf_directory(USER_PDF_DIR)

        raise ValueError(
            f"Total upload size is {total_mb:.1f} MB. "
            f"The limit is {MAX_TOTAL_UPLOAD_MB} MB."
        )

    return saved_paths

def collection_summary_dataframe() -> pd.DataFrame:
    if not papers_metadata:
        return pd.DataFrame(
            columns=[
                "Paper",
                "Pages",
                "Chunks"
            ]
        )

    return pd.DataFrame(
        [
            {
                "Paper": paper["filename"],
                "Pages": paper["page_count"],
                "Chunks": paper["chunk_count"]
            }
            for paper in papers_metadata
        ]
    )


def operational_status_markdown() -> str:
    return f'''
### Current collection

- **Collection:** {CURRENT_COLLECTION_NAME}
- **PDFs indexed:** {len(papers_metadata)}
- **Pages processed:** {sum(p["page_count"] for p in papers_metadata)}
- **Chunks created:** {len(research_chunks)}
- **Graph nodes:** {research_graph.number_of_nodes()}
- **Graph edges:** {research_graph.number_of_edges()}
- **Graph extraction failures:** {len(graph_extraction_failures)}
- **Indexing time:** {LAST_INDEXING_SECONDS:.2f} seconds
- **Active retriever:** {ACTIVE_RETRIEVER_NAME}
'''

def index_uploaded_pdfs_for_gradio(
    uploaded_files,
    progress=gr.Progress()
):
    try:
        saved_paths = copy_gradio_pdfs_to_user_directory(
            uploaded_files
        )

        # Stable ordering keeps the same uploaded collection mapped to
        # the same collection name and Pinecone namespace.
        saved_paths = sorted(
            saved_paths,
            key=lambda path: path.name.lower()
        )

        collection_label = (
            "User collection: "
            + ", ".join(
                path.stem
                for path in saved_paths[:3]
            )
        )

        if len(saved_paths) > 3:
            collection_label += (
                f" and {len(saved_paths) - 3} more"
            )

        collection_signature = "|".join(
            path.name.lower()
            for path in saved_paths
        )

        collection_digest = hashlib.sha1(
            collection_signature.encode("utf-8")
        ).hexdigest()[:10]

        collection_name = (
            f"{collection_label} [{collection_digest}]"
        )

        index_pdf_directory(
            pdf_directory=USER_PDF_DIR,
            collection_name=collection_name,
            graph_delay_seconds=8,
            progress_callback=progress
        )

        status = (
            "✅ **Indexing completed successfully.**\n\n"
            + operational_status_markdown()
        )

        graph_figure = create_graph_plot(
            research_graph
        )

        return (
            status,
            collection_summary_dataframe(),
            graph_figure
        )

    except Exception as error:
        return (
            f"❌ **Indexing failed:** {error}",
            pd.DataFrame(
                columns=[
                    "Paper",
                    "Pages",
                    "Chunks"
                ]
            ),
            create_graph_plot(
                nx.MultiDiGraph()
            )
        )

def safe_float(
    value,
    default: float = 0.0
) -> float:

    try:
        if value is None:
            return default

        numeric_value = float(value)

        if not math.isfinite(numeric_value):
            return default

        return numeric_value

    except (TypeError, ValueError):
        return default


def safe_int(
    value,
    default: int = 6,
    minimum: int = 1,
    maximum: int = 20
) -> int:

    try:
        numeric_value = int(round(float(value)))
    except (TypeError, ValueError):
        numeric_value = default

    return max(
        minimum,
        min(maximum, numeric_value)
    )


def get_claim_value(
    claim,
    attribute: str,
    default=None
):
    if isinstance(claim, dict):
        return claim.get(attribute, default)

    return getattr(
        claim,
        attribute,
        default
    )


def format_claims_table(
    claims
) -> pd.DataFrame:

    rows = []

    for index, claim in enumerate(
        claims or [],
        start=1
    ):
        status = str(
            get_claim_value(
                claim,
                "status",
                "unknown"
            )
        )

        citation_ids = (
            get_claim_value(
                claim,
                "citation_ids",
                []
            )
            or []
        )

        confidence = safe_float(
            get_claim_value(
                claim,
                "confidence",
                0.0
            )
        )

        rows.append(
            {
                "Claim": index,
                "Statement": str(
                    get_claim_value(
                        claim,
                        "claim",
                        ""
                    )
                ),
                "Status": status.title(),
                "Citations": (
                    ", ".join(
                        str(citation_id)
                        for citation_id
                        in citation_ids
                    )
                    if citation_ids
                    else "None"
                ),
                "Confidence": (
                    f"{confidence:.1%}"
                ),
                "Explanation": str(
                    get_claim_value(
                        claim,
                        "explanation",
                        ""
                    )
                )
            }
        )

    return pd.DataFrame(
        rows,
        columns=[
            "Claim",
            "Statement",
            "Status",
            "Citations",
            "Confidence",
            "Explanation"
        ]
    )


def format_evidence_markdown(
    evidence_results: list[dict]
) -> str:

    if not evidence_results:
        return "No evidence chunks were returned."

    sections = []

    for result in evidence_results:
        evidence_text = str(
            result.get(
                "context_text",
                result.get(
                    "text",
                    ""
                )
            )
        )

        if len(evidence_text) > 1200:
            evidence_text = (
                evidence_text[:1200]
                + "..."
            )

        graph_score = safe_float(
            result.get(
                "graph_score",
                0.0
            )
        )

        final_score = safe_float(
            result.get(
                "graph_enhanced_score",
                result.get(
                    "hybrid_score",
                    0.0
                )
            )
        )

        citation_id = str(
            result.get(
                "citation_id",
                "Evidence"
            )
        )

        title = str(
            result.get(
                "title",
                "Untitled paper"
            )
        )

        page_number = result.get(
            "page_number",
            "Unknown"
        )

        chunk_id = str(
            result.get(
                "chunk_id",
                "Unknown"
            )
        )

        sections.append(
            (
                f"### {citation_id} — {title}\n\n"
                f"**Page:** {page_number}  \n"
                f"**Primary chunk:** `{chunk_id}`  \n"
                f"**Context chunks:** "
                f"{', '.join(result.get('context_chunk_ids', [chunk_id]))}  \n"
                f"**Graph score:** {graph_score:.3f}  \n"
                f"**Final retrieval score:** "
                f"{final_score:.3f}\n\n"
                f"> {evidence_text}"
            )
        )

    return "\n\n---\n\n".join(
        sections
    )

def run_papertrail_app(
    question: str,
    top_k
):

    global LIVE_QUERY_HISTORY

    empty_claims = pd.DataFrame(
        columns=[
            "Claim",
            "Statement",
            "Status",
            "Citations",
            "Confidence",
            "Explanation"
        ]
    )

    clean_question = str(
        question or ""
    ).strip()

    if not INDEX_READY:
        return (
            (
                "Upload and index PDF "
                "documents first."
            ),
            (
                "No document collection is "
                "currently indexed."
            ),
            empty_claims,
            "",
            "INDEX_READY is False."
        )

    if not clean_question:
        return (
            "Enter a research question.",
            "No question was submitted.",
            empty_claims,
            "",
            "No error."
        )

    safe_top_k = safe_int(
        top_k,
        default=6,
        minimum=3,
        maximum=10
    )

    started = time.perf_counter()

    try:
        response = verified_graphrag_chain.invoke(
            {
                "question": clean_question,
                "top_k": safe_top_k
            }
        )

        total_latency = (
            time.perf_counter()
            - started
        )

        abstained = bool(
            response.get(
                "abstained",
                True
            )
        )

        support_ratio = safe_float(
            response.get(
                "support_ratio",
                0.0
            )
        )

        overall_confidence = safe_float(
            response.get(
                "overall_confidence",
                0.0
            )
        )

        retrieved_evidence = (
            response.get(
                "retrieved_evidence",
                []
            )
            or []
        )

        question_plan = response.get(
            "question_plan"
        )

        completeness = response.get(
            "completeness"
        )

        evidence_adequacy = response.get(
            "evidence_adequacy"
        )

        directly_answerable = bool(
            getattr(
                evidence_adequacy,
                "directly_answerable",
                False
            )
        )

        source_coverage = response.get(
            "source_coverage",
            {}
        )

        question_type = (
            getattr(
                question_plan,
                "question_type",
                "unknown"
            )
            if question_plan
            else "unknown"
        )

        complete = bool(
            getattr(
                completeness,
                "complete",
                False
            )
        )

        missing_aspects = (
            getattr(
                completeness,
                "missing_aspects",
                []
            )
            if completeness
            else []
        )

        decision = (
            "⚠️ **Decision: Abstained**"
            if abstained
            else (
                "✅ **Decision: "
                "Verified answer produced**"
            )
        )

        summary = (
            f"{decision}\n\n"
            f"**Collection:** "
            f"{CURRENT_COLLECTION_NAME}  \n"
            f"**Active retriever:** "
            f"{ACTIVE_RETRIEVER_NAME}  \n"
            f"**Question type:** "
            f"{question_type.title()}  \n"
            f"**Evidence directly answerable:** "
            f"{directly_answerable}  \n"
            f"**Answer complete:** "
            f"{complete}  \n"
            f"**Source coverage sufficient:** "
            f"{bool(source_coverage.get('coverage_sufficient', False))}  \n"
            f"**Cited papers:** "
            f"{source_coverage.get('cited_distinct_papers', 0)}"
            f"/{source_coverage.get('required_distinct_papers', 1)}  \n"
            f"**Automatic revision performed:** "
            f"{bool(response.get('revision_performed', False))}  \n"
            f"**Evidence sufficient:** "
            f"{bool(response.get('evidence_sufficient', False))}  \n"
            f"**Supported-claim ratio:** "
            f"{support_ratio:.1%}  \n"
            f"**Verifier confidence:** "
            f"{overall_confidence:.1%}  \n"
            f"**Retrieved chunks:** "
            f"{len(retrieved_evidence)}  \n"
            f"**End-to-end response time:** "
            f"{total_latency:.2f} seconds"
        )

        if missing_aspects:
            summary += (
                "\n\n**Missing aspects:** "
                + "; ".join(missing_aspects)
            )

        LIVE_QUERY_HISTORY.append(
            {
                "Timestamp": (
                    pd.Timestamp.now()
                ),
                "Question": clean_question,
                "Collection": (
                    CURRENT_COLLECTION_NAME
                ),
                "Question Type": (
                    question_type
                ),
                "Evidence Adequate": (
                    directly_answerable
                ),
                "Complete": complete,
                "Source Coverage": bool(
                    source_coverage.get(
                        "coverage_sufficient",
                        False
                    )
                ),
                "Revised": bool(
                    response.get(
                        "revision_performed",
                        False
                    )
                ),
                "Abstained": abstained,
                "Support Rate": (
                    support_ratio
                ),
                "Confidence": (
                    overall_confidence
                ),
                "Latency Seconds": (
                    total_latency
                ),
                "Status": "Success"
            }
        )

        LIVE_QUERY_HISTORY = (
            LIVE_QUERY_HISTORY[-100:]
        )

        return (
            str(
                response.get(
                    "answer",
                    ""
                )
            ),
            summary,
            format_claims_table(
                response.get(
                    "claims",
                    []
                )
            ),
            format_evidence_markdown(
                retrieved_evidence
            ),
            "No runtime error."
        )

    except Exception as error:
        total_latency = (
            time.perf_counter()
            - started
        )

        diagnostic_text = (
            traceback.format_exc()
        )

        print(diagnostic_text)

        LIVE_QUERY_HISTORY.append(
            {
                "Timestamp": (
                    pd.Timestamp.now()
                ),
                "Question": clean_question,
                "Collection": (
                    CURRENT_COLLECTION_NAME
                ),
                "Question Type": (
                    "unknown"
                ),
                "Evidence Adequate": False,
                "Complete": False,
                "Source Coverage": False,
                "Revised": False,
                "Abstained": None,
                "Support Rate": 0.0,
                "Confidence": 0.0,
                "Latency Seconds": (
                    total_latency
                ),
                "Status": (
                    f"Error: "
                    f"{type(error).__name__}"
                )
            }
        )

        LIVE_QUERY_HISTORY = (
            LIVE_QUERY_HISTORY[-100:]
        )

        return (
            (
                "The request could not be "
                "completed."
            ),
            (
                f"**Runtime error:** "
                f"{type(error).__name__}: "
                f"{error}"
            ),
            empty_claims,
            "",
            diagnostic_text
        )

