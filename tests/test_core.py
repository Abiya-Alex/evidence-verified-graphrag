import numpy as np

from evidence_graphrag.pipeline import (
    create_word_chunks,
    pinecone_namespace,
    text_jaccard_similarity,
    min_max_normalize,
)


def test_create_word_chunks():

    text = " ".join(
        f"word{i}"
        for i in range(600)
    )

    chunks = create_word_chunks(
        text=text,
        chunk_size=240,
        overlap=45
    )

    assert len(chunks) >= 2
    assert all(
        isinstance(chunk, str)
        for chunk in chunks
    )
    assert all(
        len(chunk.split()) > 0
        for chunk in chunks
    )


def test_pinecone_namespace_is_stable():

    name = "My Research Collection 2026"

    first = pinecone_namespace(name)
    second = pinecone_namespace(name)

    assert first == second
    assert " " not in first
    assert len(first) <= 60


def test_jaccard_similarity():

    first = (
        "retrieval augmented generation "
        "uses external evidence"
    )

    second = (
        "retrieval augmented generation "
        "uses external evidence"
    )

    different = (
        "completely unrelated sentence"
    )

    assert (
        text_jaccard_similarity(
            first,
            second
        )
        == 1.0
    )

    assert (
        text_jaccard_similarity(
            first,
            different
        )
        < 0.5
    )


def test_min_max_normalize():

    values = np.asarray(
        [10.0, 20.0, 30.0],
        dtype=np.float32
    )

    normalized = min_max_normalize(
        values
    )

    assert normalized[0] == 0.0
    assert normalized[-1] == 1.0
    assert np.all(
        normalized >= 0.0
    )
    assert np.all(
        normalized <= 1.0
    )