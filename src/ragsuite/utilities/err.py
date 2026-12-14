"""Used to handle log/system level error handling."""
import logging
from typing import NoReturn


def log_and_raise(logger: logging.Logger, err: Exception) -> NoReturn:
    # stacklevel=2: the record's function and line are the caller's, i.e. where the error
    # happened, not this helper. (The exception has no traceback yet: it is raised below.)
    logger.error(str(err), exc_info=err, stacklevel=2)
    raise err
