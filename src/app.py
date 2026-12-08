import logging
import os
import subprocess
import sys

from app_composition import build_rag_engine, setup_langsmith, init_logs
from ragsuite.core.config import load_conf
from ragsuite.core.types import QueryStr
from ragsuite.utilities import cli
from ragsuite.utilities import err
from ragsuite.utilities import string
from ragsuite.engine import RAGEngine

logger: logging.Logger = logging.getLogger(__name__)

setup_langsmith()

rag_svc: RAGEngine


def run_web_mode():
    env = os.environ.copy()
    try:
        with load_conf() as conf:
            subprocess.run(
                ["chainlit", "run", os.path.join(conf.paths.proj_dir, "src/app_cl.py")],
                env=env
            )
    except Exception as e:
        err.log_and_raise(logger, e)


def run_terminal_mode(rag_svc: RAGEngine):
    logger.info("Running terminal mode")
    try:
        while True:
            user_input: QueryStr = QueryStr(input(">> "))
            if not user_input:
                continue
            response = rag_svc.generate_answer(user_input)
            print(f"\033[96m{string.format_response(response)}\033[0m")
    except KeyboardInterrupt:
        print("\nExiting...")


if __name__ == "__main__":
    init_logs()
    logger.debug("Logging is configured")
    logger.debug("Starting RAG Assistant Application")
    args = cli.parse_args()
    if args.cl:
        # Web mode indexes documents uploaded in the chat, not ones given on the command line.
        if args.files:
            print("Web mode ignores file arguments; upload documents in the chat instead.")
        run_web_mode()
    else:
        if not args.files:
            sys.exit("Terminal mode needs at least one document: python src/app.py <files...>")
        print("Running in terminal mode. Press Ctrl+C to exit.")
        rag_svc = build_rag_engine(args.files)
        if rag_svc is None:
            err.log_and_raise(logger, RuntimeError("RAG Engine has not been initialized."))
        run_terminal_mode(rag_svc)
