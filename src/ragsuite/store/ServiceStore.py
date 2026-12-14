"""
JSON files of one pipeline service. A service is a single component of the RAG pipeline
(e.g. the splitter, the router, the LLM client); each one keeps its files in its own directory:

    <base_dir>/
        <svc_id>/               # e.g. semantic-text-splitter/
            <data_id>.json      # e.g. <doc_hash>.json ({"emb": [...], "splits": [...]})
"""

from pathlib import Path

from .JSONDiskStore import JSONDiskStore


class ServiceStore(JSONDiskStore):
    def __init__(self, base_dir: str | Path, svc_id: str, mode: str = "x"):
        """
        Args:
            base_dir:
                directory shared by all services of a kind (e.g. the sessions directory).
            svc_id:
                the service's subdirectory name.
            mode:
                default write mode ("x" or "w", see JSONDiskStore).
        """
        super().__init__(Path(base_dir) / svc_id, mode)
        self.svc_id = svc_id
