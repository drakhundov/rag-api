import logging
import tempfile
from typing import Dict, List

import anyio

from app_composition import build_rag_engine
from ragsuite.engine import RAGEngine
from ragsuite.ingestion import FileSystemReader
from ragsuite.utilities import err

logger: logging.Logger = logging.getLogger(__name__)

logger.info("Running web mode")
try:
    import chainlit as cl
except ImportError:
    err.log_and_raise(
        logger,
        ImportError(
            "chainlit is not installed. Please install it to use ChainlitWebAssistant."
        ),
    )


@cl.on_chat_start
async def start():
    # Each chat gets its own throwaway vector index, so uploads never leak between chats.
    cl.user_session.set("index_dir", tempfile.TemporaryDirectory(prefix="ragsuite-chat-"))
    cl.user_session.set("rag_engine", None)
    await cl.Message(
        "Attach documents (PDF or TXT) to a message to index them, then ask questions."
    ).send()


@cl.on_chat_end
def end():
    index_dir = cl.user_session.get("index_dir")
    if index_dir is not None:
        index_dir.cleanup()


def _load_uploads(uploads: Dict[str, str]) -> List:
    """
    Loads the uploaded files ({stored path: original name}). Chainlit stores uploads under
    random names, so each document's source is set back to the name the user uploaded,
    which is what the answer should cite.
    """
    docs = FileSystemReader().load(list(uploads))
    for doc in docs:
        doc.metadata["source"] = uploads.get(doc.metadata.get("source"), doc.metadata.get("source"))
    return docs


def _index_files(uploads: Dict[str, str], rag_svc: RAGEngine | None, index_dir: str) -> RAGEngine:
    """Builds the chat's engine on the first upload; afterwards adds documents to its index."""
    docs = _load_uploads(uploads)
    if rag_svc is None:
        return build_rag_engine(docs=docs, chroma_index_dir=index_dir)
    rag_svc.doc_retriever.add_docs(docs, do_split=True)
    return rag_svc


@cl.on_message
async def on_message(msg: cl.Message):
    uploads = {el.path: el.name for el in msg.elements if getattr(el, "path", None)}
    if uploads:
        try:
            rag_svc = await anyio.to_thread.run_sync(
                _index_files,
                uploads,
                cl.user_session.get("rag_engine"),
                cl.user_session.get("index_dir").name,
            )
        except Exception as e:
            logger.exception("Failed to index uploaded files")
            await cl.Message(f"Couldn't index the uploaded files: {e}").send()
            return
        cl.user_session.set("rag_engine", rag_svc)
        names = ", ".join(uploads.values())
        await cl.Message(f"Indexed: {names}").send()

    text = msg.content.strip()
    if not text:
        return
    rag_svc = cl.user_session.get("rag_engine")
    if rag_svc is None:
        await cl.Message("No documents indexed yet. Attach a file to your message first.").send()
        return
    response = await anyio.to_thread.run_sync(rag_svc.generate_answer, text)
    await cl.Message(response).send()
