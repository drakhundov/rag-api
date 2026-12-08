from langchain_core.language_models.fake_chat_models import FakeListChatModel

from ragsuite.core.types import QueryStr, TranslationContext
from ragsuite.query_translation import HyDETranslator, IdentityTranslator, MultiQueryTranslator

CTX = TranslationContext(query=QueryStr("original"), quantity=3, max_tokens=50)


def test_multi_query_keeps_order_and_drops_duplicates_and_blanks():
    llm = FakeListChatModel(responses=["third\nfirst\n\n  third \nsecond"])

    qlist = MultiQueryTranslator(chat_model=llm).translate(CTX)

    assert qlist.queries == ["third", "first", "second"]
    assert qlist.original_query == "original"


def test_hyde_keeps_the_passage_whole():
    passage = "Line one of a passage.\nLine two of the same passage."
    llm = FakeListChatModel(responses=[passage])

    qlist = HyDETranslator(chat_model=llm).translate(CTX)

    assert qlist.queries == [passage]


def test_identity_returns_the_query():
    assert IdentityTranslator().translate(CTX).queries == ["original"]
