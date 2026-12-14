import logging
import tempfile
from typing import Dict

import anyio

import app_bootstrap  # noqa: F401  (loads .env)
from ragsuite.service import Workspace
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
    cl.user_session.set("workspace", None)
    await cl.Message(
        "Attach documents (PDF or TXT) to a message to index them, then ask questions."
    ).send()


@cl.on_chat_end
def end():
    index_dir = cl.user_session.get("index_dir")
    if index_dir is not None:
        index_dir.cleanup()


def _index_files(uploads: Dict[str, str], workspace: Workspace | None, index_dir: str) -> Workspace:
    """
    Opens the chat's workspace on the first upload, then indexes the uploads into it.
    `uploads` maps Chainlit's stored paths (random names) to the names the user uploaded,
    which are what the answers cite.
    """
    if workspace is None:
        workspace = Workspace(index_dir)
    workspace.add_files(uploads)
    return workspace


@cl.on_message
async def on_message(msg: cl.Message):
    uploads = {el.path: el.name for el in msg.elements if getattr(el, "path", None)}
    if uploads:
        try:
            workspace = await anyio.to_thread.run_sync(
                _index_files,
                uploads,
                cl.user_session.get("workspace"),
                cl.user_session.get("index_dir").name,
            )
        except Exception as e:
            logger.exception("Failed to index uploaded files")
            await cl.Message(f"Couldn't index the uploaded files: {e}").send()
            return
        cl.user_session.set("workspace", workspace)
        names = ", ".join(uploads.values())
        await cl.Message(f"Indexed: {names}").send()

    text = msg.content.strip()
    if not text:
        return
    workspace = cl.user_session.get("workspace")
    if workspace is None:
        await cl.Message("No documents indexed yet. Attach a file to your message first.").send()
        return
    answer = await anyio.to_thread.run_sync(workspace.ask, text)
    await cl.Message(answer.text).send()
