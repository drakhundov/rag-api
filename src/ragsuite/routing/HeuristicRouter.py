"""Determines which translation techniques to use and combines its decision into a single TranslationRoute object."""

import logging
from datetime import datetime
from typing import List

from ragsuite.core.config import load_conf
from ragsuite.core.ports import LLMClient
from ragsuite.query_translation import (
    MultiQueryTranslator,
    HyDETranslator,
    IdentityTranslator,
    StepBackTranslator,
    DecompositionTranslator,
)
from .HeuristicAnalyzer import HeuristicAnalyzer
from ragsuite.store import SessionStore
from ragsuite.core.types import (
    QueryStr,
    QueryList,
    TranslationMethod,
    TranslationContext,
    TranslationRoute,
    HeuristicAnalysisParameters,
)
from ragsuite.utilities import err
from ragsuite.utilities.string import normalize_input

logger: logging.Logger = logging.getLogger(__name__)


# Interface: ports/TranslationRouter
class HeuristicRouter:
    def __init__(self, config: TranslationContext, chat_model: LLMClient):
        self.ctx = config
        self.chat_model = chat_model
        self.qlist: QueryList = QueryList(
            original_query=self.ctx.query,
            queries=[],
            route=TranslationRoute([]),
        )
        self.route_constructed: bool = False
        self.add_translation_step(TranslationMethod.IDENTITY)
        self.translator_map = {
            TranslationMethod.IDENTITY: IdentityTranslator(),
            TranslationMethod.MULTI_QUERY: MultiQueryTranslator(
                chat_model=self.chat_model
            ),
            TranslationMethod.HYDE: HyDETranslator(chat_model=self.chat_model),
            TranslationMethod.STEPBACK: StepBackTranslator(chat_model=self.chat_model),
            TranslationMethod.DECOMPOSITION: DecompositionTranslator(
                chat_model=self.chat_model
            ),
        }
        logger.debug(f"HeuristicRouter initialized (query='{self.ctx.query}')")

        self.session_store = SessionStore("heuristic_router")

    def build_route(self):
        logger.debug("Routing the query...")
        if self.route_constructed:
            logger.debug("Route already built: %s", self.qlist.route)
            return
        # Figure out the pipeline.
        q = self.ctx.query
        text: QueryStr = QueryStr(normalize_input(q))
        with load_conf() as conf:
            short_len_le = conf.router.short_query_max_words
        analyzer = HeuristicAnalyzer(
            query=text,
            params=HeuristicAnalysisParameters(short_len_le=short_len_le),
        )
        self.analysis = analyzer.analyze()

        if self.analysis["has_logical_operators"] or self.analysis["is_comparative"]:
            self.add_translation_step(TranslationMethod.DECOMPOSITION)
        if not self.analysis["is_short"]:
            self.add_translation_step(TranslationMethod.MULTI_QUERY)
        if self.analysis["is_ambiguous"]:
            self.add_translation_step(TranslationMethod.STEPBACK)
            self.add_translation_step(TranslationMethod.HYDE)

        self.route_constructed = True
        logger.debug(f"HeuristicRouter route: {self.qlist.route}")

    def add_translation_step(self, method: TranslationMethod):
        """Use to construct the route."""
        logger.debug(f"Adding translation step: {method.name}")
        if self.qlist is None:
            err.log_and_raise(logger, ValueError("`qlist` hasn't been initialized yet."))
        elif not isinstance(self.qlist, QueryList):
            err.log_and_raise(logger, ValueError("`qlist` must be an instance of QueryList."))
        elif not isinstance(method, TranslationMethod):
            err.log_and_raise(
                logger, ValueError("`method` must be an instance of TranslationMethod Enum.")
            )
        # add_step rejects a method that is already in the route (it would run twice).
        self.qlist.add_step(method)

    def run_route(self) -> QueryList:
        """Execute the route."""
        logger.debug("Running the constructed route...")
        if not self.route_constructed:
            err.log_and_raise(
                logger, RuntimeError("Route hasn't been constructed yet. Call `build_route()` first.")
            )
        self.translators: List = [
            self.translator_map[method] for method in self.qlist.route
        ]
        for translator in self.translators:
            self.qlist.extend(translator.translate(self.ctx))
        self.session_store.record(
            session_data=self.qlist.to_dict(),
            session_id=datetime.now().strftime("%Y%m%d_%H%M%S_%f"),
        )
        return self.qlist
