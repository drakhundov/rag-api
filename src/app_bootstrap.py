"""Setup shared by the entry points (app.py, app_cl.py, app_api.py): .env, logs, LangSmith."""

import logging
import os
from datetime import datetime

import dotenv

from ragsuite.core.config import load_conf
from ragsuite.utilities import cli
from ragsuite.utilities import err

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
