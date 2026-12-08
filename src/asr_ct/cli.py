"""asr-ct: run, validate and re-gate continuous-training runs.

asr-ct validate configs/whisper-small-ml.yaml
asr-ct run configs/whisper-small-ml.yaml               # dry run: train, evaluate, gate; uploads nothing
asr-ct run configs/whisper-small-ml.yaml --publish     # upload if the gate promotes
asr-ct run configs/smoke.yaml --no-mlflow              # minutes, whisper-tiny
asr-ct gate runs/<run>/results.json --config configs/whisper-small-ml.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .config import load_config
from .gate import decide


def _summary(text: str) -> None:
    """Append markdown to the GitHub Actions job summary when running in CI."""
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text + "\n")


def cmd_validate(args) -> int:
    cfg = load_config(args.config)
    print(f"{args.config}: ok  config_hash={cfg.config_hash()}  eval_fingerprint={cfg.eval_fingerprint()}")
    return 0


def cmd_run(args) -> int:  # pragma: no cover - needs the GPU stack
    from . import provenance
    from .pipeline import run_pipeline
    from .stages import HubStages
    from .tracking import MlflowTracker, NullTracker

    cfg = load_config(args.config)
    tracker = NullTracker() if args.no_mlflow else MlflowTracker(experiment=cfg.name)
    notes = [Path(f).read_text().strip() for f in args.note_file or []]
    result = run_pipeline(
        cfg,
        HubStages(),
        runs_dir=Path(args.runs_dir),
        dry_run=not args.publish,
        model=args.model,
        tracker=tracker,
        provenance=provenance.collect(cfg.base_model),
        card_notes=notes,
        resume=args.resume,
    )
    d = result.decision
    verdict = "PROMOTE" if d.promote else "REJECT"
    lines = [f"### {result.run_id}: {verdict}", "", d.reason, ""] + [f"- {c}" for c in d.checks]
    lines.append("")
    lines.append(
        f"Published: {result.published}"
        if result.published
        else "Not published" + (" (dry run)" if d.promote and not args.publish else "")
    )
    print("\n".join(lines))
    _summary("\n".join(lines))
    return 3 if args.fail_on_reject and not d.promote else 0


def cmd_gate(args) -> int:
    cfg = load_config(args.config)
    results = json.loads(Path(args.results).read_text())
    reference = args.champion or (next((m for m in results["models"] if "@" in m), None) or cfg.base_model)
    d = decide(results, args.challenger, reference, cfg.gate)
    print(f"{'PROMOTE' if d.promote else 'REJECT'}: {d.reason}")
    for c in d.checks:
        print(f"  {c}")
    return 0 if d.promote else 3


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="asr-ct", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("validate", help="check a config and print its hashes")
    v.add_argument("config")
    v.set_defaults(fn=cmd_validate)

    r = sub.add_parser("run", help="train, evaluate, gate and (with --publish) upload")
    r.add_argument("config")
    r.add_argument("--publish", action="store_true", help="upload to the Hub if the gate promotes")
    r.add_argument("--model", help="skip training and gate this model directory instead")
    r.add_argument("--runs-dir", default="runs")
    r.add_argument(
        "--resume",
        metavar="RUN_ID",
        help="continue that run in its directory: reuse its model and finished evaluations (same config only)",
    )
    r.add_argument("--no-mlflow", action="store_true")
    r.add_argument("--note-file", action="append", help="markdown appended to the model card; repeatable")
    r.add_argument("--fail-on-reject", action="store_true", help="exit 3 when the gate rejects")
    r.set_defaults(fn=cmd_run)

    g = sub.add_parser("gate", help="re-run the gate on a saved results.json")
    g.add_argument("results")
    g.add_argument("--config", required=True)
    g.add_argument("--challenger", default="challenger")
    g.add_argument("--champion", help="label to compare against (default: champion in results, else base model)")
    g.set_defaults(fn=cmd_gate)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
