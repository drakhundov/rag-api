"""Splits text based on windowed (left margin + right margin) cosine similarity."""
import logging
from datetime import datetime
from typing import List, Dict, Tuple
import re

import numpy as np
from langchain_core.documents import Document

from ragsuite.core.config import load_conf
from ragsuite.core.types import SemanticTextSplitterConfig
from ragsuite.store import CacheStore, SessionStore
from ragsuite.utilities import docutils, err, hashing, vector

logger: logging.Logger = logging.getLogger(__name__)


# Interface: ports/Splitter
class SemanticTextSplitter:
    _SPLIT_SENTENCES_RE = re.compile(r"(?<=[.!?])\s+")

    def __init__(
        self,
        bufsz: int | None = None,
        breakpoint_percentile_threshold: float | None = None,
    ):
        """
        Args:
            bufsz:
                how many neighboring sentences (on each side) form a sentence's context window.
                None uses SPLITTER.BUFFER_SIZE from the configuration.
            breakpoint_percentile_threshold:
                percentile (0-100) of the distances between adjacent windows; the text is split
                wherever the distance is above it. None uses SPLITTER.BREAKPOINT_PERCENTILE.
        """
        logger.debug("Starting SemanticTextSplitter initialization")
        with load_conf() as conf:
            if bufsz is None:
                bufsz = conf.splitter.buffer_size
            if breakpoint_percentile_threshold is None:
                breakpoint_percentile_threshold = conf.splitter.breakpoint_percentile
        if not 0 <= breakpoint_percentile_threshold <= 100:
            err.log_and_raise(
                logger,
                ValueError(
                    f"`breakpoint_percentile_threshold` must be within [0, 100], got {breakpoint_percentile_threshold}."
                ),
            )

        self.bufsz = bufsz
        self.breakpoint_percentile_threshold = breakpoint_percentile_threshold

        self.config = SemanticTextSplitterConfig(
            bufsz=self.bufsz,
            breakpoint_percentile_threshold=self.breakpoint_percentile_threshold
        )

        self.cached_splits_mng = CacheStore(svc_id="semantic-text-splitter")
        self.session_store = SessionStore(svc_id="semantic-text-splitter")

        logger.debug("SemanticTextSplitter initialized")

    def split(self, docs: List[Document]) -> List[Document]:
        """
        Chunks each Document into semantically-cohesive pieces using sentence-level embedding distances.

        Args:
            docs:
                list of documents to split
        Returns:
                list of documents (len(ret) >= len(docs))
        """
        logger.debug(f"Splitting {len(docs)} documents")
        # First pass: take cached splits and one-sentence documents as they are, and collect the
        # rest. results[i] holds document i's chunks; None until it is split below.
        results: List[List[Document] | None] = []
        to_split: List[Tuple[int, Document, List[str]]] = []  # (position, doc, sentences)
        for doc in docs:
            # * Try to retrieve chunks from cache in case they were split before.
            hit, cached_data = self.retrieve_split_from_cache(doc)
            if hit:
                logger.debug("Hit: %s", doc.page_content[:40])
                results.append(cached_data["splits"])
                continue
            sentences = self.split_into_sentences(doc.page_content)
            if len(sentences) <= 1:
                # Nothing to chunk; keep as-is.
                results.append([doc])
                continue
            to_split.append((len(results), doc, sentences))
            results.append(None)

        # Build each sentence's context window and embed the windows of all documents in one
        # call (the embedder batches the requests), rather than one call per document: a PDF
        # is one document per page, so this saves a round trip per page.
        windows = [self.windowed_concat(sentences, self.bufsz) for _, _, sentences in to_split]
        all_embs = vector.embed_texts([w for doc_windows in windows for w in doc_windows])
        offset = 0
        for (position, doc, sentences), doc_windows in zip(to_split, windows):
            embs = all_embs[offset:offset + len(doc_windows)]
            offset += len(doc_windows)
            results[position] = self._split_at_semantic_breaks(doc, sentences, embs)

        all_chunks = [chunk for chunks in results for chunk in chunks]
        self.session_store.record(
            session_data={"splits": self._serialize_docs(all_chunks)},
            session_id=datetime.now().strftime("%Y%m%d_%H%M%S_%f"),
        )
        return all_chunks

    def _split_at_semantic_breaks(self, doc: Document, sentences: List[str], embs: np.ndarray) -> List[Document]:
        """Splits `doc` where adjacent sentence windows (`embs`) are furthest apart, and caches the result."""
        logger.debug("No hit, splitting the doc: %s", doc.page_content[:40])
        # Calculate distances between adjacent windows.
        distances: List[float] = vector.calc_pairwise_semantic_distances(embs)
        if not distances:
            return [doc]

        # Determine breakpoints by percentile threshold.
        # Basically, if the distance lies at the top N %
        # of the list, we consider it to be too large and
        # seperate the sentences at that particular point.
        threshold = float(
            np.percentile(distances, self.breakpoint_percentile_threshold)
        )
        breakpoints = [i for i, d in enumerate(distances) if d > threshold]

        # Create chunk strings and wrap as Documents, inheriting metadata
        chunk_texts = SemanticTextSplitter.break_sentences_at_breakpoints(
            sentences, breakpoints
        )
        doc_splits: List[Document] = [
            Document(
                page_content=chunk_text,
                metadata=SemanticTextSplitter.inherit_metadata(doc, idx),
            )
            for idx, chunk_text in enumerate(chunk_texts)
        ]
        payload = {"conf": self.config.to_dict(), "doc": self._serialize_docs(doc_splits)}
        self.cached_splits_mng.set(cache_key=self._cache_key(doc), data=payload)
        return doc_splits

    def _cache_key(self, doc: Document) -> str:
        """
        The splits depend on the document and on the configuration, so both go into the key:
        changing the configuration then misses the cache instead of hitting stale splits.
        """
        return hashing.compute_hash([docutils.compute_doc_hash(doc), self.config.to_dict()])

    def retrieve_split_from_cache(self, doc: Document) -> Tuple[bool, Dict]:
        hit, cached = self.cached_splits_mng.get(cache_key=self._cache_key(doc))
        if not hit or cached is None or cached.get("conf") != self.config.to_dict():
            return False, {}
        return True, {
            **cached,
            "splits": self._deserialize_docs(cached.get("doc", [])),
        }

    @staticmethod
    def _serialize_docs(docs: List[Document]) -> List[Dict]:
        return [
            {
                "page_content": doc.page_content,
                "metadata": doc.metadata or {},
            }
            for doc in docs
        ]

    @staticmethod
    def _deserialize_docs(docs: List[Dict]) -> List[Document]:
        return [
            Document(page_content=doc["page_content"], metadata=doc.get("metadata", {}))
            for doc in docs
        ]

    @staticmethod
    def inherit_metadata(parent: Document, chunk_index: int) -> Dict:
        essential_metadata_keys = ("id", "source", "page", "doc_id")
        meta = dict(parent.metadata or {})
        if "parent_id" not in meta:
            for k in essential_metadata_keys:
                if k in meta:
                    meta["parent_id"] = meta[k]
                    break
            else:
                # Stable across runs (unlike id(parent)), since splits are cached on disk.
                meta["parent_id"] = docutils.compute_doc_hash(parent)
        meta["chunk_index"] = chunk_index
        return meta

    @staticmethod
    def break_sentences_at_breakpoints(
        sentences: List[str], breakpoint_indices: List[int]
    ) -> List[str]:
        """
        Create chunk strings by splitting sentences at given breakpoint indices.
        Breakpoints refer to the boundary AFTER sentence i, i.e., between i and i+1.
        """
        if not sentences:
            return []
        chunks: List[str] = []
        start = 0
        for bp in breakpoint_indices:
            end = bp + 1  # include sentence at index bp
            chunks.append(" ".join(sentences[start:end]))
            start = end
        # last chunk
        if start < len(sentences):
            chunks.append(" ".join(sentences[start:]))
        return [c.strip() for c in chunks if c and c.strip()]

    @staticmethod
    def split_into_sentences(text: str) -> List[str]:
        """
        Splits a given text into sentences based on punctuation and removes extra spaces.

        The text is split at punctuation marks (e.g., '.', '!', '?') followed by whitespace.
        Empty or whitespace-only sentences are excluded from the result.

        Args:
            text (str): The input text to split into sentences.

        Returns:
            List[str]: A list of cleaned sentences.
        """
        if not text:
            return []
        parts = SemanticTextSplitter._SPLIT_SENTENCES_RE.split(text)
        return [p.strip() for p in parts if p and p.strip()]

    @staticmethod
    def windowed_concat(sentences: List[str], bufsz: int) -> List[str]:
        """
        Concatenates a window of surrounding sentences for each sentence in the input list.

        For each sentence, this function includes up to `bufsz` sentences to the left and right,
        concatenating them into a single string. At the edges of the list, the window is adjusted
        to include only available sentences.

        Args:
            sentences (List[str]): A list of sentences to process.
            bufsz (int): The number of surrounding sentences to include on each side.

        Returns:
            List[str]: A list of concatenated strings, one for each sentence in the input list.

        Raises:
            ValueError: If `bufsz` is negative.
        """
        if bufsz < 0:
            err.log_and_raise(logger, ValueError("`bufsz` must be a positive integer."))
        n = len(sentences)
        windowed = []
        for i in range(n):
            start = max(0, i - bufsz)
            end = min(n, i + bufsz + 1)
            windowed.append(" ".join(sentences[start:end]))
        return windowed
