"""The research worker's tool set, selected by the session's recorded behavior."""

from parsec.config import RunConfig, behaviour_level
from parsec.retrieval.embeddings import EmbeddingCache, HashedNgramEmbedder
from parsec.retrieval.fetcher import Fetcher
from parsec.retrieval.search_provider import SearchProvider
from parsec.store.dag import DagStore
from parsec.store.documents import DocumentStore
from parsec.store.spans import SpanStore
from parsec.tools.base import Tool
from parsec.tools.fetch import FetchTool
from parsec.tools.read_span import ReadSpanTool
from parsec.tools.record_premises import RecordPremisesTool
from parsec.tools.search_broad import SearchBroadTool
from parsec.tools.search_within import SearchWithinTool


def subagent_tools(
    config: RunConfig,
    provider: SearchProvider | None,
    fetcher: Fetcher,
    spans: SpanStore,
    dag: DagStore,
    documents: DocumentStore,
) -> list[Tool]:
    tools: list[Tool] = [
        FetchTool(fetcher, spans),
        RecordPremisesTool(dag, spans, documents),
        SearchWithinTool(spans, EmbeddingCache(spans.conn, HashedNgramEmbedder())),
    ]
    if provider is not None:
        tools.append(SearchBroadTool(provider))
    if behaviour_level(config.span_reading) >= 1:
        tools.append(ReadSpanTool(spans))
    return tools
