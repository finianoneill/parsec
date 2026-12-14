"""Read an exact slice of a span visible to this research worker."""

from pydantic import BaseModel, ConfigDict, Field

from parsec.store.spans import SpanStore
from parsec.tools.base import ToolContext
from parsec.tools.search_within import VISIBILITY_RULE, visible_documents


class ReadSpanInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    span_id: str = Field(min_length=1, description="Span ID returned by fetch or search_within")
    offset: int = Field(default=0, ge=0, description="Character offset from the start of the span")
    length: int = Field(default=800, ge=1, le=1200, description="Maximum characters to read")


class ReadSpanTool:
    name = "read_span"
    description = (
        "Read exact text beyond a span preview. Start at offset 0 and follow next_offset "
        "until (end of span). Offsets are relative to this span, not the document."
    )
    input_model = ReadSpanInput
    max_context_chars = 1600

    def __init__(self, spans: SpanStore):
        self.spans = spans

    async def run(self, input: ReadSpanInput, ctx: ToolContext) -> tuple[dict, str]:
        row = self.spans.get(input.span_id)
        # A later fetch can turn an unknown ID into an invisible one on replay.
        if row is None or row["doc_hash"] not in visible_documents(ctx):
            raise ValueError(VISIBILITY_RULE)

        total = len(row["text"])
        start = input.offset
        if start >= total:
            raise ValueError(f"offset {start} outside span of length {total} (start at 0)")
        end = min(total, start + input.length)
        text = row["text"][start:end]
        next_offset = end if end < total else None
        full = {
            "span_id": input.span_id, "offset": start, "end": end, "total": total,
            "text": text, "next_offset": next_offset,
        }
        marker = f"next_offset: {end}" if next_offset is not None else "(end of span)"
        return full, f"[{input.span_id} {start}–{end} of {total}] {text}\n{marker}"
