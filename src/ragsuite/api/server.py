"""
HTTP search API over per-app workspaces. `create_app()` builds it; `src/app_api.py` serves it.

    GET  /health                    liveness
    POST /apps               admin  create an app                -> its id and token
    POST /apps/{app_id}/token admin  issue a new token            -> the app's older tokens stop working
    POST /documents          app    upload files to index (multipart, field "files")
    POST /search             app    semantic search over the app's chunks
    POST /ask                app    answer from the app's documents, with sources

Admin requests send `X-Admin-Key: <API_ADMIN_KEY>`, app requests `Authorization: Bearer <token>`.
Both secrets are read from the environment when the app is created.
"""

import hmac
import logging
import shutil
import tempfile
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, List, NoReturn

import jwt
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from langchain_core.documents import Document
from pydantic import BaseModel, Field

from ragsuite.core.config import load_conf
from ragsuite.core.credentials import get_secret
from ragsuite.core.types import QueryStr
from ragsuite.service import Workspace
from ragsuite.utilities import err

from . import tokens
from .AppStore import AppRecord, AppStore

logger: logging.Logger = logging.getLogger(__name__)


class CreateAppRequest(BaseModel):
    name: str = Field(min_length=1)


class TokenResponse(BaseModel):
    app_id: str
    token: str
    expires_at: datetime


class IndexResponse(BaseModel):
    indexed: List[str]


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    # None uses RETRIEVAL.TOP_K from the configuration.
    top_k: int | None = Field(default=None, ge=1)


class AskRequest(BaseModel):
    query: str = Field(min_length=1)


class Chunk(BaseModel):
    content: str
    source: str | None
    # The printed page label of PDFs (e.g. "3"); None for formats without pages.
    page: str | None


class SearchResponse(BaseModel):
    results: List[Chunk]


class AskResponse(BaseModel):
    answer: str
    sources: List[Chunk]


def _chunk(doc: Document) -> Chunk:
    meta = doc.metadata or {}
    page = meta.get("page_label")
    if page is None and isinstance(meta.get("page"), int):
        # The PDF loader's "page" is 0-based.
        page = meta["page"] + 1
    return Chunk(
        content=doc.page_content,
        source=meta.get("source"),
        page=None if page is None else str(page),
    )


def create_app() -> FastAPI:
    with load_conf() as conf:
        store = AppStore(conf.paths.apps_dir)
        token_ttl_seconds = conf.server.token_ttl_seconds
    # Read up front, so a server without its secrets fails at startup, not at the first request.
    token_secret = get_secret("API_TOKEN_SECRET")
    admin_key = get_secret("API_ADMIN_KEY")

    # One workspace per app, opened on first use and kept while the process runs.
    workspaces: Dict[str, Workspace] = {}
    workspaces_lock = threading.Lock()

    def workspace_of(app: AppRecord) -> Workspace:
        with workspaces_lock:
            if app.app_id not in workspaces:
                workspaces[app.app_id] = Workspace(store.index_dir(app.app_id))
            return workspaces[app.app_id]

    def unauthorized(detail: str) -> NoReturn:
        err.log_and_raise(
            logger,
            HTTPException(status.HTTP_401_UNAUTHORIZED, detail, headers={"WWW-Authenticate": "Bearer"}),
        )

    def require_admin(x_admin_key: str | None = Header(default=None)) -> None:
        expected = admin_key.get_secret_value().encode()
        # compare_digest takes as long for a near miss as for a wild guess.
        if x_admin_key is None or not hmac.compare_digest(x_admin_key.encode(), expected):
            err.log_and_raise(
                logger, HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing or wrong admin key")
            )

    bearer = HTTPBearer(auto_error=False)

    def current_app(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)) -> AppRecord:
        if credentials is None:
            unauthorized("Missing bearer token")
        try:
            claims = tokens.read_token(credentials.credentials, token_secret)
        except jwt.InvalidTokenError as e:
            unauthorized(f"Invalid token: {e}")
        app = store.get(claims.app_id)
        if app is None or app.token_version != claims.token_version:
            unauthorized("Token revoked")
        return app

    def issue(app: AppRecord) -> TokenResponse:
        token, expires_at = tokens.issue_token(
            app.app_id, app.token_version, token_secret, token_ttl_seconds
        )
        return TokenResponse(app_id=app.app_id, token=token, expires_at=expires_at)

    api = FastAPI(title="ragsuite search API")

    @api.get("/health")
    def health() -> Dict[str, str]:
        return {"status": "ok"}

    @api.post(
        "/apps",
        response_model=TokenResponse,
        status_code=status.HTTP_201_CREATED,
        dependencies=[Depends(require_admin)],
    )
    def new_app(body: CreateAppRequest) -> TokenResponse:
        return issue(store.create(body.name))

    @api.post("/apps/{app_id}/token", response_model=TokenResponse, dependencies=[Depends(require_admin)])
    def rotate_token(app_id: str) -> TokenResponse:
        app = store.rotate_token(app_id)
        if app is None:
            err.log_and_raise(logger, HTTPException(status.HTTP_404_NOT_FOUND, f"No app `{app_id}`"))
        return issue(app)

    @api.post("/documents", response_model=IndexResponse)
    def add_documents(
        files: List[UploadFile] = File(...), app: AppRecord = Depends(current_app)
    ) -> IndexResponse:
        workspace = workspace_of(app)
        with tempfile.TemporaryDirectory(prefix="ragsuite-upload-") as tmp:
            # Stored under neutral names (only the extension, which picks the loader, is kept);
            # the documents cite the uploaded names.
            stored: Dict[str, str] = {}
            for i, upload in enumerate(files):
                name = Path(upload.filename or f"upload-{i}").name
                path = Path(tmp) / f"{i}{Path(name).suffix.lower()}"
                with open(path, "wb") as out:
                    shutil.copyfileobj(upload.file, out)
                stored[str(path)] = name
            try:
                indexed = workspace.add_files(stored)
            except ValueError as e:
                # Unsupported format or malformed file (DocumentFormatError is a ValueError).
                err.log_and_raise(logger, HTTPException(status.HTTP_400_BAD_REQUEST, str(e)))
        return IndexResponse(indexed=indexed)

    @api.post("/search", response_model=SearchResponse)
    def search(body: SearchRequest, app: AppRecord = Depends(current_app)) -> SearchResponse:
        docs = workspace_of(app).search(QueryStr(body.query), top_k=body.top_k)
        return SearchResponse(results=[_chunk(doc) for doc in docs])

    @api.post("/ask", response_model=AskResponse)
    def ask(body: AskRequest, app: AppRecord = Depends(current_app)) -> AskResponse:
        answer = workspace_of(app).ask(QueryStr(body.query))
        return AskResponse(answer=answer.text, sources=[_chunk(doc) for doc in answer.sources])

    return api
