"""Command-line interface for parsec (G7: split by command group).

This package re-exports the public CLI helpers and test seams (`adapter_factory`,
`fetch_transport`, `make_adapter`, `RealClock`, `RunConfig`, `console`, `EXIT_*`)
so `import parsec.cli as cli` works identically to the former monolithic module.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import httpx
from rich.console import Console

from parsec.config import Clock, RealClock, RunConfig
from parsec.db.connection import open_db
from parsec.gateway.base import ModelAdapter
from parsec.loop.agent import OrchestratorLoop
from parsec.store.blobs import BlobStore

console = Console()

EXIT_OK = 0
EXIT_USAGE = 1
EXIT_PARTIAL = 3
EXIT_ERROR = 4

# Test seams: integration tests patch these on `parsec.cli` to run the full CLI
# path with a scripted adapter and a mock HTTP transport, no network or keys.
adapter_factory: Callable[[RunConfig], ModelAdapter] | None = None
fetch_transport: httpx.AsyncBaseTransport | None = None


def _open(data_dir: Path):
    conn = open_db(data_dir / "parsec.db")
    blobs = BlobStore(data_dir / "blobs")
    return conn, blobs


def make_adapter(config: RunConfig):
    if adapter_factory is not None:
        return adapter_factory(config)
    from parsec.runtime import build_adapter

    return build_adapter(config)


def _build_loop(config: RunConfig, conn, blobs: BlobStore, clock: Clock) -> OrchestratorLoop:
    from parsec.runtime import build_runtime

    return build_runtime(
        config,
        conn,
        blobs,
        clock,
        make_adapter(config),
        transport=fetch_transport,
    ).loop


from parsec.cli.ask import cmd_ask, cmd_demo  # noqa: E402
from parsec.cli.calibrate import _extract_label_pairs, cmd_calibrate  # noqa: E402
from parsec.cli.eval import cmd_eval  # noqa: E402
from parsec.cli.parser import build_parser  # noqa: E402
from parsec.cli.render import (  # noqa: E402
    SteeringReader,
    compose_in_editor,
    display_answer,
    format_coverage,
    handle_steer_line,
    render_brief_for_editor,
)
from parsec.cli.session import (  # noqa: E402
    cmd_diff,
    cmd_fork,
    cmd_judge,
    cmd_notebook,
    cmd_refresh,
    cmd_replay,
    cmd_sessions,
    cmd_spans,
    cmd_verify,
    cmd_watch,
)

__all__ = [
    "EXIT_ERROR",
    "EXIT_OK",
    "EXIT_PARTIAL",
    "EXIT_USAGE",
    "RealClock",
    "RunConfig",
    "SteeringReader",
    "_extract_label_pairs",
    "adapter_factory",
    "build_parser",
    "cmd_ask",
    "cmd_calibrate",
    "cmd_demo",
    "cmd_diff",
    "cmd_eval",
    "cmd_fork",
    "cmd_judge",
    "cmd_notebook",
    "cmd_refresh",
    "cmd_replay",
    "cmd_sessions",
    "cmd_spans",
    "cmd_verify",
    "cmd_watch",
    "compose_in_editor",
    "console",
    "display_answer",
    "fetch_transport",
    "format_coverage",
    "handle_steer_line",
    "main",
    "make_adapter",
    "render_brief_for_editor",
]


def main(argv: list[str] | None = None) -> int:
    from parsec.user_config import apply_config, load_user_config

    parser = build_parser()
    config, _sources = load_user_config()
    apply_config(parser, config)
    args = parser.parse_args(argv)
    if args.command is None:
        from parsec.interactive import run_interactive

        return run_interactive(args.data_dir, config_sources=_sources, user_config=config)
    handlers = {
        "ask": cmd_ask,
        "demo": cmd_demo,
        "replay": cmd_replay,
        "verify": cmd_verify,
        "diff": cmd_diff,
        "refresh": cmd_refresh,
        "watch": cmd_watch,
        "fork": cmd_fork,
        "judge": cmd_judge,
        "eval": cmd_eval,
        "calibrate": cmd_calibrate,
        "sessions": cmd_sessions,
        "notebook": cmd_notebook,
        "spans": cmd_spans,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
