import pytest
from langchain_core.documents import Document

from conftest import FakeEmbeddings
from ragsuite.ingestion import SemanticTextSplitter

TEXT = (
    "Cats purr. Cats nap a lot. Cats chase mice. "
    "Zebra zigzags. Zebra zone. Zebra fuzz buzz. "
    "Cats purr again. Cats nap more."
)


def test_split_produces_coherent_chunks_with_inherited_metadata():
    splitter = SemanticTextSplitter()
    doc = Document(page_content=TEXT, metadata={"source": "animals.txt"})

    chunks = splitter.split([doc])

    # With the configured 95th percentile only the largest jumps split the text,
    # so there are far fewer chunks than sentences.
    assert 1 < len(chunks) < len(splitter.split_into_sentences(TEXT))
    assert " ".join(c.page_content for c in chunks) == " ".join(splitter.split_into_sentences(TEXT))
    assert all(c.metadata["source"] == "animals.txt" for c in chunks)
    assert [c.metadata["chunk_index"] for c in chunks] == list(range(len(chunks)))
    assert all(c.metadata["parent_id"] == "animals.txt" for c in chunks)


def test_second_split_hits_the_cache():
    doc = Document(page_content=TEXT, metadata={"source": "animals.txt"})
    first = SemanticTextSplitter().split([doc])
    calls_after_first = len(FakeEmbeddings.calls)

    second = SemanticTextSplitter().split([doc])

    assert len(FakeEmbeddings.calls) == calls_after_first
    assert [c.page_content for c in second] == [c.page_content for c in first]


def test_changed_configuration_misses_the_cache(proj_dir):
    doc = Document(page_content=TEXT, metadata={"source": "animals.txt"})
    split_cache_dir = proj_dir / "cache" / "semantic-text-splitter"
    SemanticTextSplitter().split([doc])
    assert len(list(split_cache_dir.iterdir())) == 1

    # A different configuration gets its own cache entry instead of reusing stale splits
    # (the embeddings themselves are still reused from the embedder's cache).
    SemanticTextSplitter(breakpoint_percentile_threshold=50).split([doc])

    assert len(list(split_cache_dir.iterdir())) == 2


def test_percentile_outside_0_100_is_rejected():
    with pytest.raises(ValueError):
        SemanticTextSplitter(breakpoint_percentile_threshold=101)


def test_single_sentence_is_kept_as_is():
    doc = Document(page_content="Just one sentence.", metadata={"source": "one.txt"})

    assert SemanticTextSplitter().split([doc]) == [doc]
