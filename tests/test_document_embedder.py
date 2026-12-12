import pytest
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_openai import OpenAIEmbeddings

from conftest import reset_singletons, write_config
from ragsuite.embedding import DocumentEmbedder


def use_embedder(proj_dir, provider: str, model_name: str, **overrides) -> DocumentEmbedder:
    write_config(proj_dir, EMBEDDER={"PROVIDER": provider, "MODEL_NAME": model_name}, **overrides)
    reset_singletons()
    return DocumentEmbedder()


def test_openrouter_embeds_through_its_openai_compatible_endpoint(proj_dir, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")

    backend = use_embedder(proj_dir, "openrouter", "sentence-transformers/all-minilm-l6-v2")._backend

    assert isinstance(backend, OpenAIEmbeddings)
    assert backend.openai_api_base == "https://openrouter.ai/api/v1"
    assert backend.model == "sentence-transformers/all-minilm-l6-v2"
    assert backend.openai_api_key.get_secret_value() == "or-key"
    # Plain texts and float vectors: what non-OpenAI servers understand.
    assert backend.check_embedding_ctx_length is False
    assert backend.model_kwargs == {"encoding_format": "float"}


def test_huggingface_embeds_through_its_feature_extraction_api(proj_dir, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf-key")

    backend = use_embedder(proj_dir, "huggingface", "sentence-transformers/all-MiniLM-L6-v2")._backend

    assert isinstance(backend, HuggingFaceEndpointEmbeddings)
    assert backend.model == "sentence-transformers/all-MiniLM-L6-v2"
    assert backend.huggingfacehub_api_token == "hf-key"


def test_provider_without_an_embedder_is_rejected(proj_dir):
    chat_only = {"chat-only": {"BASE_URL": "http://x.invalid/v1", "API_KEY_ENV": "FAKE_API_KEY"}}

    with pytest.raises(ValueError, match="No embedder for provider `chat-only`"):
        use_embedder(proj_dir, "chat-only", "m", PROVIDERS=chat_only)
