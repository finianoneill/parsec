"""Regression comparison: two eval-result files, identical corpora, did the
harness get worse? This is what makes any change measurable.

M8 statistics: identical frozen corpora make this a paired-differences
setting (per Anthropic's "Adding Error Bars to Evals") — per-axis verdicts
come from the mean paired per-case delta with a 95% CI, not from comparing
two independent means. Three states per axis:

  regressed    — mean delta < -epsilon AND the CI excludes zero (n>=2)
  improved     — mean delta > +epsilon AND the CI excludes zero (n>=2)
  inconclusive — everything else (including single-case comparisons within
                 epsilon and CIs straddling zero)

Per-case deltas are still reported with an epsilon flag for triage; gating
should use the axis verdicts.

M15: the axes are discovered from each file's metric manifest (the union
of both sides; pre-M15 files fall back to the original five), and every
axis carries its tier. Only MECHANICAL axes can flip `ok` — an advisory
axis (the synthesis judge) reports its verdict and nothing more, which is
what "the judge never gates" has always meant (§6, T9).

Two rules make the verdict safe to gate on:

  direction — each axis declares whether higher or lower is better (the
              manifest carries it; older files default to "higher"). Deltas
              are reported raw (after - before); "regressed" and "improved"
              are judged in the axis's own direction, so an error score
              falling from 0.40 to 0.10 is an improvement.
  coverage  — a comparison is only as good as what both runs measured. A
              case present in one run only, a metric present in one
              manifest only, a mechanical score present on one side only,
              or two files disagreeing about an axis's direction each make
              the comparison NOT ok: a regression cannot hide by deleting
              the case that would have shown it. Loss histograms
(M15.2) are diffed per pattern alongside, so a change reads as "retrieval
losses 3 → 0, extraction losses 1 → 4" and not only as a score moving.

G3 adds two switches for gating the deterministic (harness) tier, where a
case scores identically on every run and so a single moved number is a
real change, not noise:

  strict      — any per-case mechanical score that moved the wrong way,
                however little (compared unrounded), fails the comparison, as
                does a case that errored in B and not in A, including a case
                A did not have. The statistical verdicts are still computed and
                reported; they stay the gate for the live tier.
  allow_added — cases and metrics present only in B (the newer run), and
                mechanical scores B has where A has none, are not coverage
                problems. Anything present only in A still fails: a removal
                is how a regression would hide.

Two rules hold in every mode. A payload with a duplicate case ID, a
duplicate metric, an unknown direction or a non-finite score is not
compared: a dict keyed by case would silently keep one of the duplicates.
And each metric's tier comes from A, the baseline: two files that disagree
on a metric's tier are not comparable, so the newer run cannot stop a
metric gating by relabelling it advisory.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from parsec.evals.losses import CATEGORY, LossPattern, histogram_from_results

LEGACY_AXES = ("citation_faithfulness", "coverage", "nugget_recall", "claim_support", "synthesis")
LEGACY_TIERS = {axis: ("advisory" if axis == "synthesis" else "mechanical") for axis in LEGACY_AXES}
Z95 = 1.96


@dataclass
class AxisDelta:
    case_id: str
    axis: str
    before: float | None
    after: float | None
    delta: float | None  # raw: after - before
    regressed: bool      # moved the wrong way by more than epsilon, per the axis's direction
    tier: str = "mechanical"
    worse: bool = False  # moved the wrong way by any amount, per the axis's direction


@dataclass
class AxisVerdict:
    axis: str
    verdict: str  # improved | regressed | inconclusive
    n_cases: int
    mean_delta: float | None
    ci95: float | None  # half-width; None when n < 2
    tier: str = "mechanical"
    direction: str = "higher"  # which way is better; mean_delta itself is raw

    def to_payload(self) -> dict:
        return {
            "axis": self.axis,
            "verdict": self.verdict,
            "n_cases": self.n_cases,
            "mean_delta": self.mean_delta,
            "ci95": self.ci95,
            "tier": self.tier,
            "direction": self.direction,
        }


@dataclass
class LossDelta:
    pattern: str
    category: str
    before: int
    after: int

    @property
    def delta(self) -> int:
        return self.after - self.before

    def to_payload(self) -> dict:
        return {
            "pattern": self.pattern,
            "category": self.category,
            "before": self.before,
            "after": self.after,
            "delta": self.delta,
        }


@dataclass
class Comparison:
    deltas: list[AxisDelta] = field(default_factory=list)
    verdicts: list[AxisVerdict] = field(default_factory=list)
    loss_deltas: list[LossDelta] = field(default_factory=list)
    only_in_a: list[str] = field(default_factory=list)
    only_in_b: list[str] = field(default_factory=list)
    # Metrics declared by one run's manifest and not the other's.
    metrics_only_in_a: list[str] = field(default_factory=list)
    metrics_only_in_b: list[str] = field(default_factory=list)
    # Axes the two files declare with different directions or tiers.
    direction_conflicts: list[str] = field(default_factory=list)
    tier_conflicts: list[str] = field(default_factory=list)
    # Why a payload cannot be read safely (duplicates, bad values).
    invalid: list[str] = field(default_factory=list)
    # (case_id, axis) where a mechanical score exists on one side only.
    unpaired_scores: list[tuple[str, str]] = field(default_factory=list)
    strict: bool = False
    allow_added: bool = False
    # Cases with an error in B and none in A.
    newly_errored: list[str] = field(default_factory=list)

    @property
    def coverage_problems(self) -> list[str]:
        """Why the two runs are not comparable, in words; empty when they
        measured the same cases with the same metrics."""
        problems: list[str] = list(self.invalid)
        if self.only_in_a:
            problems.append(f"case(s) missing from B: {', '.join(self.only_in_a)}")
        if self.only_in_b and not self.allow_added:
            problems.append(f"case(s) missing from A: {', '.join(self.only_in_b)}")
        if self.metrics_only_in_a:
            problems.append(f"metric(s) missing from B: {', '.join(self.metrics_only_in_a)}")
        if self.metrics_only_in_b and not self.allow_added:
            problems.append(f"metric(s) missing from A: {', '.join(self.metrics_only_in_b)}")
        if self.direction_conflicts:
            problems.append(
                "runs disagree on which direction is better for: "
                + ", ".join(self.direction_conflicts)
            )
        if self.tier_conflicts:
            problems.append(
                "runs disagree on whether these metrics gate (tier): "
                + ", ".join(self.tier_conflicts)
            )
        if self.unpaired_scores:
            pairs = ", ".join(f"{case}/{axis}" for case, axis in self.unpaired_scores)
            problems.append(f"mechanical score present in one run only: {pairs}")
        return problems

    @property
    def regressions(self) -> list[AxisDelta]:
        return [d for d in self.deltas if d.regressed]

    @property
    def strict_failures(self) -> list[AxisDelta]:
        """Per-case mechanical deltas in the wrong direction by any amount;
        gating only under `strict`."""
        if not self.strict:
            return []
        return [d for d in self.deltas if d.worse and d.tier == "mechanical"]

    @property
    def regressed_axes(self) -> list[AxisVerdict]:
        """Mechanical axes that regressed — the gating set."""
        return [v for v in self.verdicts if v.verdict == "regressed" and v.tier == "mechanical"]

    @property
    def advisory_regressions(self) -> list[AxisVerdict]:
        """Advisory axes that regressed: reported, never gating."""
        return [v for v in self.verdicts if v.verdict == "regressed" and v.tier != "mechanical"]

    @property
    def ok(self) -> bool:
        return (
            not self.regressed_axes
            and not self.coverage_problems
            and not self.strict_failures
            and not (self.strict and self.newly_errored)
        )

    def to_payload(self) -> dict:
        return {
            "ok": self.ok,
            "verdicts": [v.to_payload() for v in self.verdicts],
            "advisory_regressions": [v.axis for v in self.advisory_regressions],
            "regressions": [d.__dict__ for d in self.regressions],
            "deltas": [d.__dict__ for d in self.deltas],
            "loss_deltas": [d.to_payload() for d in self.loss_deltas],
            "only_in_a": self.only_in_a,
            "only_in_b": self.only_in_b,
            "coverage_problems": self.coverage_problems,
            "strict": self.strict,
            "allow_added": self.allow_added,
            "strict_failures": [d.__dict__ for d in self.strict_failures],
            "newly_errored": self.newly_errored,
            "invalid": self.invalid,
            "tier_conflicts": self.tier_conflicts,
        }


def _axis_verdict(
    axis: str, deltas: list[float], epsilon: float, tier: str, direction: str = "higher"
) -> AxisVerdict:
    """Verdict from raw paired deltas. The test is run on `gain` — the delta
    oriented so positive always means better — while the reported mean stays
    raw, so the table shows what actually happened to the number."""
    n = len(deltas)
    if n == 0:
        return AxisVerdict(axis, "inconclusive", 0, None, None, tier, direction)
    sign = 1.0 if direction == "higher" else -1.0
    mean = sum(deltas) / n
    gain = sign * mean
    if n == 1:
        # no variance estimate: fall back to the practical-significance floor
        verdict = "regressed" if gain < -epsilon else "improved" if gain > epsilon else "inconclusive"
        return AxisVerdict(axis, verdict, 1, round(mean, 6), None, tier, direction)
    variance = sum((d - mean) ** 2 for d in deltas) / (n - 1)
    ci95 = Z95 * math.sqrt(variance / n)
    if gain < -epsilon and gain + ci95 < 0:
        verdict = "regressed"
    elif gain > epsilon and gain - ci95 > 0:
        verdict = "improved"
    else:
        verdict = "inconclusive"
    return AxisVerdict(axis, verdict, n, round(mean, 6), round(ci95, 6), tier, direction)


def _manifest_entries(payload: dict) -> list[dict]:
    """A file's metric manifest; a file without one (pre-M15) declares the
    legacy five."""
    return payload.get("metrics") or [
        {"name": axis, "tier": LEGACY_TIERS[axis]} for axis in LEGACY_AXES
    ]


def discover_axes(a: dict, b: dict) -> tuple[list[str], dict[str, str]]:
    """(axes in manifest order, axis -> tier) from both files' metric
    manifests; a file without one (pre-M15) contributes the legacy five.
    A metric's tier is A's (the baseline) when A declares it."""
    axes: list[str] = []
    tiers: dict[str, str] = {}
    for payload in (a, b):
        for entry in _manifest_entries(payload):
            if entry["name"] not in tiers:
                axes.append(entry["name"])
                tiers[entry["name"]] = entry.get("tier", "mechanical")
    return axes, tiers


DIRECTIONS = ("higher", "lower")


def validate_payload(payload: dict, side: str) -> list[str]:
    """Why a results payload cannot be compared safely; empty when it can."""
    problems: list[str] = []
    case_ids = [r["case_id"] for r in payload["results"]]
    duplicates = sorted({c for c in case_ids if case_ids.count(c) > 1})
    if duplicates:
        problems.append(f"duplicate case ID(s) in {side}: {', '.join(duplicates)}")
    names = [e["name"] for e in _manifest_entries(payload)]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        problems.append(f"duplicate metric(s) in {side}: {', '.join(duplicates)}")
    bad = sorted(
        e["name"] for e in _manifest_entries(payload)
        if e.get("direction", "higher") not in DIRECTIONS
    )
    if bad:
        problems.append(f"unknown direction in {side} for: {', '.join(bad)}")
    nonfinite = sorted(
        f"{r['case_id']}/{axis}"
        for r in payload["results"]
        for axis, value in r["scores"].items()
        if isinstance(value, (int, float)) and not math.isfinite(value)
    )
    if nonfinite:
        problems.append(f"non-finite score(s) in {side}: {', '.join(nonfinite)}")
    return problems


def _moved_wrong_way(before: float, after: float, direction: str) -> bool:
    """Compared unrounded: 0.9 -> 0.8999999 is a drop."""
    return after < before if direction == "higher" else after > before


def compare_runs(
    a: dict,
    b: dict,
    epsilon: float = 0.05,
    *,
    strict: bool = False,
    allow_added: bool = False,
) -> Comparison:
    """a/b are eval-result payloads as written by `parsec eval run`; b is the
    newer run. See the module docstring for `strict` and `allow_added`."""
    invalid = validate_payload(a, "A") + validate_payload(b, "B")
    axes, tiers = discover_axes(a, b)
    tiers_a = {e["name"]: e.get("tier", "mechanical") for e in _manifest_entries(a)}
    tiers_b = {e["name"]: e.get("tier", "mechanical") for e in _manifest_entries(b)}
    declared_a = {e["name"]: e.get("direction", "higher") for e in _manifest_entries(a)}
    declared_b = {e["name"]: e.get("direction", "higher") for e in _manifest_entries(b)}
    directions = {**declared_a, **declared_b}
    a_by_case = {r["case_id"]: r for r in a["results"]}
    b_by_case = {r["case_id"]: r for r in b["results"]}
    comparison = Comparison(
        only_in_a=sorted(set(a_by_case) - set(b_by_case)),
        only_in_b=sorted(set(b_by_case) - set(a_by_case)),
        metrics_only_in_a=[axis for axis in axes if axis not in declared_b],
        metrics_only_in_b=[axis for axis in axes if axis not in declared_a],
        direction_conflicts=[
            axis
            for axis in axes
            if axis in declared_a and axis in declared_b and declared_a[axis] != declared_b[axis]
        ],
        tier_conflicts=[
            axis
            for axis in axes
            if axis in tiers_a and axis in tiers_b and tiers_a[axis] != tiers_b[axis]
        ],
        invalid=invalid,
        strict=strict,
        allow_added=allow_added,
        # every case in B: one A does not have counts as not having errored
        newly_errored=sorted(
            case_id
            for case_id, result in b_by_case.items()
            if result.get("error") and not a_by_case.get(case_id, {}).get("error")
        ),
    )
    paired: dict[str, list[float]] = {axis: [] for axis in axes}
    for case_id in sorted(set(a_by_case) & set(b_by_case)):
        sa, sb = a_by_case[case_id]["scores"], b_by_case[case_id]["scores"]
        for axis in axes:
            before, after = sa.get(axis), sb.get(axis)
            if before is None and after is None:
                continue
            delta = None if (before is None or after is None) else round(after - before, 6)
            regressed = worse = False
            if delta is not None:
                paired[axis].append(delta)
                gain = delta if directions[axis] == "higher" else -delta
                regressed = gain < -epsilon
                worse = _moved_wrong_way(before, after, directions[axis])
            elif (
                tiers[axis] == "mechanical"
                and axis in declared_a
                and axis in declared_b
                # a score B gained is an addition, not a loss
                and not (allow_added and before is None)
            ):
                # Both runs claim to measure this axis, one produced no
                # score: not a delta, and not something to wave through.
                comparison.unpaired_scores.append((case_id, axis))
            comparison.deltas.append(
                AxisDelta(case_id, axis, before, after, delta, regressed, tiers[axis], worse)
            )
    for axis in axes:
        if paired[axis] or any(d.axis == axis for d in comparison.deltas):
            comparison.verdicts.append(
                _axis_verdict(axis, paired[axis], epsilon, tiers[axis], directions[axis])
            )

    shared = set(a_by_case) & set(b_by_case)
    before = histogram_from_results([r for r in a["results"] if r["case_id"] in shared])
    after = histogram_from_results([r for r in b["results"] if r["case_id"] in shared])
    for pattern in LossPattern:
        if pattern.value in before or pattern.value in after:
            comparison.loss_deltas.append(
                LossDelta(
                    pattern.value, CATEGORY[pattern],
                    before.get(pattern.value, 0), after.get(pattern.value, 0),
                )
            )
    return comparison
