from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.prompts import PromptTemplate

from ragsuite.core.types import QueryStr
from ragsuite.llm import OpenAIClient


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
