import argparse
import sys
from functools import lru_cache, wraps
from typing import Sequence, Callable


@lru_cache(maxsize=1)
def parse_args(sys_args: Sequence[str] | None = None) -> argparse.Namespace:
    if sys_args is None:
        sys_args = sys.argv[1:]
    parser = argparse.ArgumentParser(
        description="Run the RAG Assistant in different modes."
    )
    parser.add_argument(
        "files",
        nargs="*",
        help="PDF or text files to ingest before starting the assistant.",
    )
    parser.add_argument(
        "--cl", action="store_true", help="Run the assistant in Chainlit web mode."
    )
    parser.add_argument(
        "--shell", action="store_true", help="Run the assistant in shell mode."
    )
    return parser.parse_args(list(sys_args))


def with_temp_message(message: str) -> Callable:
    """Decorator to show a temporary message while executing a function."""

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            with TempMsg(message):
                return func(*args, **kwargs)

        return wrapper

    return decorator


class TempMsg:
    """Context manager that shows `msg` while the block runs, then clears the line."""

    def __init__(self, msg: str):
        self.msg = msg

    def __enter__(self):
        print(f"\r{self.msg}", end="", flush=True)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # Cleared even when the block raises, so the message doesn't stick to the next output.
        print("\r\033[K", end="", flush=True)
