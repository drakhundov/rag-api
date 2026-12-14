import logging
import os
from datetime import datetime
from typing import List

import dotenv
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate

from ragsuite.core.config import load_conf
from ragsuite.ingestion import FileSystemReader, SemanticTextSplitter
from ragsuite.llm import OpenAIClient
from ragsuite.utilities import cli
from ragsuite.utilities import err
from ragsuite.vectorstore import ChromaDocumentRetriever
from ragsuite.engine import RAGEngine

logger: logging.Logger = logging.getLogger(__name__)

# The library reads secrets from the environment and never loads `.env` itself, so the
# entry points do it here. Variables that are already set take precedence over the file.
dotenv.load_dotenv()


# Ensure imports could omit "src".
# sys.path.append(os.path.dirname(os.path.abspath(__file__)))


def setup_langsmith(must: bool = False):
    if not os.getenv("LANGCHAIN_API_KEY"):
        if must:
            err.log_and_raise(logger, ValueError("Must set up langchain API key"))
        return
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_PROJECT"] = "RAG"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


@cli.with_temp_message(message="Initializing logs...")
def init_logs() -> logging.Logger:
    with load_conf() as conf:
        LOGS_DIR = conf.paths.logs_dir
    os.makedirs(LOGS_DIR, exist_ok=True)
    logging.basicConfig(
        level=logging.DEBUG,
        # The source (module logger, function, line) makes every line traceable to its code.
        format="%(asctime)s [%(levelname)s] %(name)s:%(funcName)s:%(lineno)d: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler(
                os.path.join(
                    LOGS_DIR, datetime.strftime(datetime.now(), "%Y%m%d_%H%M%S.log")
                ),
                mode="a",
                encoding="utf-8",
            ),
        ],
        force=True,
    )
    return logging.getLogger(__name__)


@cli.with_temp_message(message="Building RAG Engine...")
def build_rag_engine(
    filepaths: List[str] | None = None,
    chroma_index_dir: str | None = None,
    docs: List[Document] | None = None,
) -> RAGEngine:
    """
    Args:
        filepaths:
            documents to load and index before answering.
        chroma_index_dir:
            where to keep the vector index. None uses the default directory from the configuration.
        docs:
            already loaded documents to index (e.g. uploads whose metadata the caller adjusted).
    """
    loaded_docs = list(docs or [])
    if filepaths:
        loaded_docs.extend(FileSystemReader().load(filepaths))
    doc_retriever = ChromaDocumentRetriever(
        docs=loaded_docs,
        text_splitter=SemanticTextSplitter(),  # Use default config.
        chroma_index_dir=chroma_index_dir,
    )
    # Use default LLM configuration (model name).
    chat_model = OpenAIClient()
    with load_conf() as conf:
        sys_prompt_template = PromptTemplate(
            input_variables=conf.prompt_templ_lst.system.input_variables,
            template=conf.prompt_templ_lst.system.template,
        )
    return RAGEngine(
        doc_retriever=doc_retriever,
        chat_model=chat_model,
        sys_prompt_template=sys_prompt_template,
        rrf_conf=None,  # Use default config.
    )
