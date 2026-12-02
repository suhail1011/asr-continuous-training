"""The evaluation gate: decide whether a challenger replaces the champion. Pure functions, no I/O."""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import GateSection


@dataclass
class Decision:
    promote: bool
    reason: str
    checks: list[str] = field(default_factory=list)


def _metric(results: dict, model: str, split: str, metric: str) -> dict:
    """{'value', 'low', 'high'} for a model/split, Malayalam-normalized, as written by whisper_ml.evaluate."""
    try:
        return results["models"][model][split]["scores"]["malayalam"][metric]
    except KeyError as exc:
        raise ValueError(f"results have no {metric} for {model} on {split}") from exc


def decide(results: dict, challenger: str, champion: str, gate: GateSection) -> Decision:
    """Promote only if the challenger beats the reference on the gate split and does not regress elsewhere.

    The reference is the published champion, or the zero-shot base model when nothing is published yet.
    Lower is better for both WER and CER.
    """
    new = _metric(results, challenger, gate.split, gate.metric)
    old = _metric(results, champion, gate.split, gate.metric)
    name = f"{gate.metric.upper()} on {gate.split}"
    checks: list[str] = []

    if gate.mode == "significant":
        ok = new["high"] < old["low"] and old["value"] - new["value"] >= gate.min_improvement
        checks.append(
            f"{name}: challenger {new['value']:.2f} [{new['low']:.2f}-{new['high']:.2f}] vs reference "
            f"{old['value']:.2f} [{old['low']:.2f}-{old['high']:.2f}] -> "
            + ("CIs separate" if new["high"] < old["low"] else "CIs overlap")
        )
    else:
        ok = old["value"] - new["value"] >= gate.min_improvement
        checks.append(
            f"{name}: challenger {new['value']:.2f} vs reference {old['value']:.2f} "
            f"(needs >= {gate.min_improvement:.2f} points better)"
        )
    if not ok:
        return Decision(False, f"Not better than the reference on {name}.", checks)

    for split, allowed in gate.max_regression.items():
        n = _metric(results, challenger, split, gate.metric)["value"]
        o = _metric(results, champion, split, gate.metric)["value"]
        checks.append(f"{gate.metric.upper()} on {split}: challenger {n:.2f} vs reference {o:.2f} (may lose {allowed})")
        if n - o > allowed:
            return Decision(False, f"Regresses on {split} by {n - o:.2f} points (allowed {allowed}).", checks)

    return Decision(True, f"Better than the reference on {name}.", checks)
