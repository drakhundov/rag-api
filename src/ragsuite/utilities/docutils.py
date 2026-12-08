from typing import Dict, List

from langchain_core.documents import Document

from ragsuite.utilities import hashing


def get_unique_union(docs: List[Document]) -> List[Document]:
    """Drops duplicate documents (same content and metadata), keeping the first occurrence in order."""
    unique: Dict[str, Document] = {}
    for doc in docs:
        unique.setdefault(compute_doc_hash(doc), doc)
    return list(unique.values())


def compute_doc_hash(doc: Document) -> str:
    payload = {
        "page_content": getattr(doc, "page_content", "") or "",
        "metadata": getattr(doc, "metadata", {}) or {},
    }
    return hashing.compute_hash(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def hash_documents(docs: List[Document]) -> List[str]:
    return [compute_doc_hash(doc) for doc in docs]
