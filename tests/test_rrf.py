from langchain_core.documents import Document

from ragsuite.core.types import RRFConfig
from ragsuite.engine import RAGEngine


def create_dummy_doc(doc_id: str) -> Document:
    return Document(page_content=f"content of {doc_id}", id=doc_id)


def fuse(rankings, top_k: int, k_rrf: int = 1):
    engine = RAGEngine(
        doc_retriever=None, chat_model=None, sys_prompt_template=None,
        rrf_conf=RRFConfig(top_k=top_k, k_rrf=k_rrf),
    )
    return [d.id for d in engine.perform_rrf(rankings)]


def test_basic_fusion_order():
    """
    ranking_a: doc1, doc2, doc3; ranking_b: doc2, doc1, doc4.
    doc1 and doc2 tie; ties keep first-seen order.
    """
    ranking_a = [create_dummy_doc("doc1"), create_dummy_doc("doc2"), create_dummy_doc("doc3")]
    ranking_b = [create_dummy_doc("doc2"), create_dummy_doc("doc1"), create_dummy_doc("doc4")]

    assert fuse([ranking_a, ranking_b], top_k=10) == ["doc1", "doc2", "doc3", "doc4"]


def test_top_k_truncation():
    ranking_a = [create_dummy_doc("a1"), create_dummy_doc("a2"), create_dummy_doc("a3")]
    ranking_b = [create_dummy_doc("b1"), create_dummy_doc("a1"), create_dummy_doc("b2")]

    ids = fuse([ranking_a, ranking_b], top_k=2)
    assert ids == ["a1", "b1"]


def test_documents_without_id_are_told_apart_by_content():
    """Two chunks sharing their first 80 characters must not be merged."""
    prefix = "x" * 80
    first = Document(page_content=prefix + " first")
    second = Document(page_content=prefix + " second")

    engine = RAGEngine(
        doc_retriever=None, chat_model=None, sys_prompt_template=None,
        rrf_conf=RRFConfig(top_k=10, k_rrf=1),
    )
    assert engine.perform_rrf([[first], [second]]) == [first, second]


def test_default_rrf_config_comes_from_the_configuration():
    engine = RAGEngine(doc_retriever=None, chat_model=None, sys_prompt_template=None, rrf_conf=None)

    assert engine.rrf_conf == RRFConfig(top_k=5, k_rrf=60)
