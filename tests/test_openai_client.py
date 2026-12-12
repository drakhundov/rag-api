import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.prompts import PromptTemplate

from conftest import write_config
from ragsuite.core.config import load_conf
from ragsuite.core.types import QueryStr
from ragsuite.llm import OpenAIClient


@pytest.mark.parametrize(
    "provider, base_url, key_env",
    [
        ("openrouter", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
        ("huggingface", "https://router.huggingface.co/v1", "HF_TOKEN"),
    ],
)
def test_client_uses_the_configured_provider(proj_dir, monkeypatch, provider, base_url, key_env):
    write_config(proj_dir, LLM={"PROVIDER": provider, "MODEL_NAME": "some/model"})
    load_conf.cache_clear()
    monkeypatch.setenv(key_env, f"{provider}-key")

    llm = OpenAIClient()._llm_model

    assert llm.openai_api_base == base_url
    assert llm.model_name == "some/model"
    assert llm.openai_api_key.get_secret_value() == f"{provider}-key"


def test_missing_key_names_the_provider_variable(proj_dir, monkeypatch):
    write_config(proj_dir, LLM={"PROVIDER": "openrouter"})
    load_conf.cache_clear()
    monkeypatch.delenv("OPENROUTER_API_KEY")

    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        OpenAIClient()


def test_format_context_shows_source_and_page():
    docs = [
        Document(page_content=" pdf text ", metadata={"source": "/a/b/report.pdf", "page": 2, "page_label": "3"}),
        Document(page_content="no label", metadata={"source": "notes.pdf", "page": 0}),
        Document(page_content="plain", metadata={"source": "/x/text.txt"}),
    ]

    assert OpenAIClient.format_context(docs) == (
        "[1] report.pdf, p.3\npdf text\n\n[2] notes.pdf, p.1\nno label\n\n[3] text.txt\nplain"
    )


def test_generate_sends_formatted_context_and_records_the_session(proj_dir):
    client = OpenAIClient()
    client._llm_model = FakeListChatModel(responses=["the answer"])
    templ = PromptTemplate(input_variables=["context", "query"], template="{context}|{query}")

    answer = client.generate(templ, QueryStr("q?"), [Document(page_content="c", metadata={"source": "f.txt"})])

    assert answer == "the answer"
    [session] = list((proj_dir / "sessions" / "openai-client").iterdir())
    assert "[1] f.txt\\nc" in session.read_text()
