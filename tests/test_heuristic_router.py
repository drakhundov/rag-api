import json

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from ragsuite.core.types import (
    HeuristicAnalysisParameters,
    QueryStr,
    TranslationContext,
    TranslationMethod,
)
from ragsuite.routing import HeuristicAnalyzer, HeuristicRouter


def make_router(query: str, responses=("generated query",)) -> HeuristicRouter:
    return HeuristicRouter(
        config=TranslationContext(query=QueryStr(query), quantity=2, max_tokens=50),
        chat_model=FakeListChatModel(responses=list(responses)),
    )


def test_analyze_and_check_format():
    analyzer = HeuristicAnalyzer("How to bake a cake?", HeuristicAnalysisParameters(short_len_le=3))
    analysis = analyzer.analyze()

    assert analysis["is_question"] is True
    assert analysis["is_how_to"] is True
    assert analysis["is_short"] is False
    assert HeuristicAnalyzer.check_format(analysis) is True


def test_short_query_routes_to_identity_only():
    router = make_router("What is RAG?")
    router.build_route()

    assert router.qlist.route == [TranslationMethod.IDENTITY]


def test_long_comparative_query_adds_decomposition_and_multi_query():
    router = make_router(
        "Is the first project harder than the second project and which one needs more registers?"
    )
    router.build_route()

    assert router.qlist.route == [
        TranslationMethod.IDENTITY,
        TranslationMethod.DECOMPOSITION,
        TranslationMethod.MULTI_QUERY,
    ]


def test_building_the_route_twice_does_not_duplicate_steps():
    router = make_router("Maybe the constitution could say something about elections?")
    router.build_route()
    route = list(router.qlist.route)
    router.build_route()

    assert router.qlist.route == route


def test_run_route_collects_queries_and_records_a_serializable_session(proj_dir):
    router = make_router(
        "Which project could possibly need more memory than the other one in the end?",
        responses=["q1\nq2", "q1\nq3", "passage", "q4"] * 2,
    )
    router.build_route()
    qlist = router.run_route()

    assert qlist[0] == "Which project could possibly need more memory than the other one in the end?"
    assert len(qlist) > 1
    session_files = list((proj_dir / "sessions" / "heuristic_router").iterdir())
    assert len(session_files) == 1
    recorded = json.loads(session_files[0].read_text())
    assert recorded["route"][0] == TranslationMethod.IDENTITY.value
