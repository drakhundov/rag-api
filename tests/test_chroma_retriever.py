from langchain_core.documents import Document

from ragsuite.vectorstore import ChromaDocumentRetriever


class NoSplit:
    """Splitter that keeps documents whole, so the test controls the chunks."""

    def split(self, docs):
        return docs


def make_docs():
    return [
        Document(page_content="Cats purr and nap.", metadata={"source": "cats.txt"}),
        Document(page_content="Zebras zigzag in the zone.", metadata={"source": "zebras.txt"}),
    ]


def count(retriever: ChromaDocumentRetriever) -> int:
    return retriever.vs._collection.count()


def test_reindexing_the_same_documents_does_not_duplicate_chunks(tmp_path):
    retriever = ChromaDocumentRetriever(make_docs(), NoSplit(), chroma_index_dir=str(tmp_path / "idx"))
    assert count(retriever) == 2

    retriever.add_docs(make_docs() + make_docs(), do_split=True)

    assert count(retriever) == 2


def test_retrieve_returns_documents_with_ids(tmp_path):
    retriever = ChromaDocumentRetriever(make_docs(), NoSplit(), chroma_index_dir=str(tmp_path / "idx"))

    [best] = retriever.retrieve("zebra zigzag zone", top_k=1)

    assert best.metadata["source"] == "zebras.txt"
    assert best.id


def test_empty_document_list_creates_an_empty_index(tmp_path):
    retriever = ChromaDocumentRetriever([], NoSplit(), chroma_index_dir=str(tmp_path / "idx"))

    assert count(retriever) == 0
    assert retriever.retrieve("anything") == []


def test_invoke_is_langchain_compatible(tmp_path):
    retriever = ChromaDocumentRetriever(make_docs(), NoSplit(), chroma_index_dir=str(tmp_path / "idx"))

    assert retriever.invoke("cats purr")
