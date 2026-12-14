import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from pydantic import SecretStr

from conftest import write_config
from ragsuite.api import create_app
from ragsuite.api import tokens
from ragsuite.core.config import load_conf
from ragsuite.core.types import Answer
from ragsuite.service import Workspace

ADMIN = {"X-Admin-Key": "admin-key"}
SECRET = "token-secret"


@pytest.fixture
def client(proj_dir, monkeypatch) -> TestClient:
    monkeypatch.setenv("API_ADMIN_KEY", "admin-key")
    monkeypatch.setenv("API_TOKEN_SECRET", SECRET)
    return TestClient(create_app())


def new_app(client: TestClient, name: str = "demo") -> dict:
    response = client.post("/apps", json={"name": name}, headers=ADMIN)
    assert response.status_code == 201
    return response.json()


def bearer(app: dict) -> dict:
    return {"Authorization": f"Bearer {app['token']}"}


def upload(client: TestClient, app: dict, name: str, text: str):
    return client.post("/documents", files={"files": (name, text.encode(), "text/plain")}, headers=bearer(app))


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


@pytest.mark.parametrize("headers", [{}, {"X-Admin-Key": "wrong"}])
def test_creating_an_app_needs_the_admin_key(client, headers):
    assert client.post("/apps", json={"name": "x"}, headers=headers).status_code == 401


def test_upload_then_search_cites_the_uploaded_name(client):
    app = new_app(client)

    response = upload(client, app, "notes.txt", "the launch is on tuesday")
    assert response.status_code == 200
    assert response.json() == {"indexed": ["notes.txt"]}

    response = client.post("/search", json={"query": "launch", "top_k": 1}, headers=bearer(app))
    assert response.status_code == 200
    [chunk] = response.json()["results"]
    assert chunk["source"] == "notes.txt"
    assert "tuesday" in chunk["content"]
    assert chunk["page"] is None


def test_apps_only_see_their_own_documents(client):
    first, second = new_app(client, "first"), new_app(client, "second")
    upload(client, first, "a.txt", "secret plans")

    response = client.post("/search", json={"query": "secret plans"}, headers=bearer(second))

    assert response.json() == {"results": []}


def test_ask_returns_the_answer_with_its_sources(client, monkeypatch):
    app = new_app(client)
    source = Document(page_content="p", metadata={"source": "r.pdf", "page": 2, "page_label": "iii"})
    monkeypatch.setattr(Workspace, "ask", lambda self, query: Answer(text=f"re: {query}", sources=[source]))

    response = client.post("/ask", json={"query": "why?"}, headers=bearer(app))

    assert response.json() == {
        "answer": "re: why?",
        "sources": [{"content": "p", "source": "r.pdf", "page": "iii"}],
    }


def test_rotating_a_token_revokes_the_old_one(client):
    app = new_app(client)

    response = client.post(f"/apps/{app['app_id']}/token", headers=ADMIN)
    assert response.status_code == 200
    rotated = response.json()

    old = client.post("/search", json={"query": "q"}, headers=bearer(app))
    assert old.status_code == 401 and old.json()["detail"] == "Token revoked"
    assert client.post("/search", json={"query": "q"}, headers=bearer(rotated)).status_code == 200


def test_rotating_needs_the_admin_key_and_an_existing_app(client):
    app = new_app(client)

    assert client.post(f"/apps/{app['app_id']}/token").status_code == 401
    assert client.post(f"/apps/{'0' * 32}/token", headers=ADMIN).status_code == 404
    assert client.post("/apps/..%2Fx/token", headers=ADMIN).status_code == 404


@pytest.mark.parametrize(
    "token",
    [
        None,
        "not-a-jwt",
        # Signed with another secret.
        tokens.issue_token("0" * 32, 1, SecretStr("other-secret"), 60)[0],
        # Expired.
        tokens.issue_token("0" * 32, 1, SecretStr(SECRET), -60)[0],
    ],
)
def test_app_endpoints_reject_bad_tokens(client, token):
    headers = {} if token is None else {"Authorization": f"Bearer {token}"}

    assert client.post("/search", json={"query": "q"}, headers=headers).status_code == 401


def test_unsupported_upload_is_a_client_error(client):
    app = new_app(client)

    response = client.post(
        "/documents", files={"files": ("run.exe", b"MZ", "application/octet-stream")}, headers=bearer(app)
    )

    assert response.status_code == 400


def test_server_needs_its_secrets(proj_dir, monkeypatch):
    monkeypatch.delenv("API_TOKEN_SECRET", raising=False)
    monkeypatch.setenv("API_ADMIN_KEY", "admin-key")

    with pytest.raises(ValueError, match="API_TOKEN_SECRET"):
        create_app()


def test_tokens_expire_after_the_configured_ttl(proj_dir, monkeypatch):
    write_config(proj_dir, SERVER={"TOKEN_TTL_SECONDS": -1})
    load_conf.cache_clear()
    monkeypatch.setenv("API_ADMIN_KEY", "admin-key")
    monkeypatch.setenv("API_TOKEN_SECRET", SECRET)
    client = TestClient(create_app())

    app = new_app(client)

    assert client.post("/search", json={"query": "q"}, headers=bearer(app)).status_code == 401
