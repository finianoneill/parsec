"""`parsec calibrate` command handler."""

from __future__ import annotations

import json

from rich.table import Table

import parsec.cli as cli


def _extract_label_pairs(data) -> list[tuple[float, int]]:
    """Accept a bare list of {credence, label} pairs, an object with a
    top-level "labels" list, or an eval results file whose per-case results
    carry harvested labels."""
    if isinstance(data, dict):
        if "results" in data:
            items = [pair for result in data["results"] for pair in (result.get("labels") or [])]
        else:
            items = data.get("labels", [])
    else:
        items = data
    return [(float(item["credence"]), int(item["label"])) for item in items]


def cmd_calibrate(args) -> int:
    from parsec.verify.calibration import MIN_LABELS, RECOMMENDED_LABELS, calibration_report

    pairs: list[tuple[float, int]] = []
    for path in args.labels:
        pairs += _extract_label_pairs(json.loads(path.read_text(encoding="utf-8")))
    if len(pairs) < MIN_LABELS:
        cli.console.print(
            f"[red]calibration needs at least {MIN_LABELS} labeled claims; got {len(pairs)}[/red]"
        )
        return cli.EXIT_USAGE

    payload = calibration_report(pairs)
    out = args.out or (args.data_dir / "calibration.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    cli.console.print(f"fitted Platt scaling on {payload['n']} labeled claims")
    metrics = Table("metric", "raw heuristic", "calibrated")
    metrics.add_row("Brier", f"{payload['brier_raw']:.4f}", f"{payload['brier_calibrated']:.4f}")
    metrics.add_row(
        "smooth ECE", f"{payload['smooth_ece_raw']:.4f}", f"{payload['smooth_ece_calibrated']:.4f}"
    )
    cli.console.print(metrics)
    ranges = ", ".join(f"{t} = {lo}–{hi}%" for t, (lo, hi) in payload["tier_ranges"].items())
    cli.console.print(f"tier ranges (calibrated): {ranges}")
    rc = Table("coverage", "risk")
    for point in payload["risk_coverage"]:
        rc.add_row(f"{point['coverage']:.0%}", f"{point['risk']:.1%}")
    cli.console.print(rc)
    if payload["underpowered"]:
        cli.console.print(
            f"[yellow]only {payload['n']} labels (< {RECOMMENDED_LABELS}): the fit is weak — "
            "treat ranges as provisional and keep labeling[/yellow]"
        )
    cli.console.print(f"→ {out}  (pass to `parsec ask --calibration {out}` for range-backed tiers)")
    return cli.EXIT_OK
