"""
Entry point of terminal mode and Chainlit web mode.

    uv run rag-cli <files...>     # index the files, then answer questions in the terminal
    uv run rag-chainlit           # web chat; documents are uploaded in the chat
    python src/app.py [--cl] [files...]
"""

import logging
import subprocess
import sys
from pathlib import Path

from app_bootstrap import setup_langsmith, init_logs
from ragsuite.core.config import load_conf
from ragsuite.core.types import QueryStr
from ragsuite.service import Workspace
from ragsuite.utilities import cli
from ragsuite.utilities import err
from ragsuite.utilities import string

logger: logging.Logger = logging.getLogger(__name__)

setup_langsmith()


def run_web_mode():
    with load_conf() as conf:
        proj_dir = conf.paths.proj_dir
    try:
        # Chainlit reads `.chainlit/config.toml` from its working directory: the project root.
        subprocess.run(
            [sys.executable, "-m", "chainlit", "run", str(Path(__file__).with_name("app_cl.py"))],
            cwd=proj_dir,
        )
    except Exception as e:
        err.log_and_raise(logger, e)


def open_workspace(files: list[str]) -> Workspace:
    """Terminal mode's workspace: the configured index, with `files` indexed into it."""
    with cli.TempMsg("Indexing documents..."):
        workspace = Workspace()
        workspace.add_files(files)
    return workspace


def run_terminal_mode(workspace: Workspace):
    logger.info("Running terminal mode")
    try:
        while True:
            user_input: QueryStr = QueryStr(input(">> "))
            if not user_input:
                continue
            answer = workspace.ask(user_input)
            print(f"\033[96m{string.format_response(answer.text)}\033[0m")
    # Ctrl+C, or Ctrl+D / the end of piped input.
    except (KeyboardInterrupt, EOFError):
        print("\nExiting...")


def main():
    """`rag-cli`: terminal mode, or Chainlit with --cl."""
    init_logs()
    logger.debug("Starting RAG Assistant Application")
    args = cli.parse_args()
    if args.cl:
        # Web mode indexes documents uploaded in the chat, not ones given on the command line.
        if args.files:
            print("Web mode ignores file arguments; upload documents in the chat instead.")
        run_web_mode()
        return
    if not args.files:
        sys.exit("Terminal mode needs at least one document: rag-cli <files...>")
    print("Running in terminal mode. Press Ctrl+C to exit.")
    run_terminal_mode(open_workspace(args.files))


def main_chainlit():
    """`rag-chainlit`: the Chainlit web app."""
    init_logs()
    run_web_mode()


if __name__ == "__main__":
    main()
