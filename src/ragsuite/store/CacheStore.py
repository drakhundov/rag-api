"""
A centralized unit for caching data used across components.
Might save time and resources by avoiding redundant computation.
! They are stored strictly in the cache directory defined in the configuration files.
"""

import json
import logging
import os
import time
from typing import Dict, Tuple, Any

from ragsuite.core.config import load_conf
from .ServiceStore import ServiceStore

logger: logging.Logger = logging.getLogger(__name__)


# All the components that might rely on this:
# - ChromaDocumentRetriever
# - QueryTranslators
# - TextSplitters

class CacheStore(ServiceStore):
    """
    Used to store processed data for future use (e.g. document splits)
    !Critical points:
    — collisions
    """

    def __init__(self, svc_id: str):
        """Initialized by each service individually."""
        with load_conf() as conf:
            cache_dir = conf.paths.cache_dir
            # Cache expires within Time-To-Live seconds.
            self.ttl_seconds = conf.cache.ttl_seconds
        super().__init__(cache_dir, svc_id)

    def set(self, cache_key: str, data: Dict[str, Any]) -> bool:
        try:
            self.dump(data, cache_key)
            return True

        except FileExistsError as e:
            # ! For cache managing, collision is a serious error.
            logger.exception("Cache key collision detected: %s", e.filename)
        except PermissionError as e:
            logger.exception("Don't have permission for: %s %s", e.filename, e.strerror)
        except OSError as e:
            logger.exception("OS level failure writing to %s: %s", e.filename, e.strerror)
        except TypeError:
            logger.warning("Format mismatch when saving cache: %s", cache_key)
        except Exception as e:
            logger.exception("Unexpected error when saving cache: %s", cache_key)

        return False

    def get(self, cache_key: str) -> Tuple[bool, Dict[str, Any] | None]:
        try:
            t = time.time() - os.path.getmtime(self.path(cache_key))
            if t > self.ttl_seconds:
                logger.debug("Cache cache_key=%s expired. File age: %s", cache_key, t)
                self.delete(cache_key)
                return False, None

            return True, self.load(cache_key)

        except FileNotFoundError as e:
            # A miss is the normal case for new data, not a problem worth a warning.
            logger.debug("Cache miss: %s", cache_key)
        except PermissionError as e:
            logger.exception("Don't have permission for: %s %s", e.filename, e.strerror)
        except OSError as e:
            logger.exception("OS level failure reading from %s: %s", e.filename, e.strerror)
        except json.JSONDecodeError:
            logger.warning("Cache file is corrupted or contains invalid JSON: %s", cache_key)
        except Exception as e:
            logger.exception("Unexpected error when loading cache: %s", cache_key)

        return False, None

    def retrieve_all_cache(self) -> Tuple[bool, Dict[str, Any] | None]:
        all_caches = {}
        for cache_key in self.keys():
            is_success, cache_data = self.get(cache_key)
            if is_success:
                all_caches[cache_key] = cache_data
        return True, all_caches
