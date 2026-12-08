"""Orchestration: train -> evaluate -> gate -> publish, with a manifest recording what each run used.

Stages are injected (see `stages.HubStages` for the real ones), so the control flow is unit-tested
without a GPU, datasets or network.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import yaml

from .config import PipelineConfig
from .gate import Decision, decide
from .tracking import NullTracker, Tracker


@dataclass
class Champion:
    """The model currently published at `repo_id`; `revision is None` means nothing is published yet."""

    repo_id: str
    revision: str | None = None
    results: dict | None = None  # its published results.json


class Stages(Protocol):
    def train(self, cfg: PipelineConfig, out_dir: Path, report_to: list[str]) -> Path: ...

    def evaluate(self, models: dict[str, str], cfg: PipelineConfig, work_dir: Path) -> dict:
        """Evaluate {label: model id or path}; return whisper_ml results keyed by label."""
        ...

    def champion(self, repo_id: str) -> Champion: ...

    def publish(self, cfg: PipelineConfig, model_dir: Path, files: dict[str, str], message: str) -> str:
        """Upload the model folder plus `files` ({path in repo: text}); return the commit URL."""
        ...


@dataclass
class RunResult:
    run_id: str
    run_dir: Path
    decision: Decision
    published: str | None
    manifest: dict[str, Any] = field(default_factory=dict)


def make_run_id(cfg: PipelineConfig, now: datetime | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    return f"{cfg.name}-{now:%Y%m%d-%H%M%S}-{cfg.config_hash()}"


def scores_for(results: dict, label: str, splits: list[str]) -> dict[str, float]:
    """Flat metrics for tracking, e.g. {'test/wer': 44.9, 'test/wer_low': 44.0, ...}."""
    out: dict[str, float] = {}
    for split in splits:
        entry = results["models"].get(label, {}).get(split)
        if not entry:
            continue
        for metric, r in entry["scores"]["malayalam"].items():
            out[f"{split}/{metric}"] = r["value"]
            out[f"{split}/{metric}_low"] = r["low"]
            out[f"{split}/{metric}_high"] = r["high"]
    return out


def _reusable(champion: Champion, cfg: PipelineConfig) -> dict:
    """Champion and base-model results from the published results.json, if computed under the same eval setup."""
    pub = champion.results or {}
    if pub.get("fingerprint") != cfg.eval_fingerprint():
        return {}
    models = pub.get("models", {})
    reuse = {}
    if champion.repo_id in models and all(s in models[champion.repo_id] for s in cfg.eval.splits):
        reuse["champion"] = models[champion.repo_id]
    if cfg.base_model in models and all(s in models[cfg.base_model] for s in cfg.eval.splits):
        reuse["base"] = models[cfg.base_model]
    return reuse


def _load_resumable(run_dir: Path, cfg: PipelineConfig) -> dict[str, Any]:
    """The manifest of an earlier run, if it was made with this exact config (else resuming would mix setups)."""
    path = run_dir / "manifest.json"
    if not path.exists():
        raise ValueError(f"cannot resume: no manifest.json in {run_dir}")
    manifest = json.loads(path.read_text())
    for key, now in [("config_hash", cfg.config_hash()), ("eval_fingerprint", cfg.eval_fingerprint())]:
        if manifest.get(key) != now:
            raise ValueError(f"cannot resume {run_dir.name}: its {key} is {manifest.get(key)}, this config's is {now}")
    return manifest


def run_pipeline(
    cfg: PipelineConfig,
    stages: Stages,
    *,
    runs_dir: Path = Path("runs"),
    dry_run: bool = True,
    model: str | None = None,
    tracker: Tracker | None = None,
    provenance: dict[str, Any] | None = None,
    card_notes: list[str] | None = None,
    resume: str | None = None,
) -> RunResult:
    """Run every stage. With `model`, skip training and gate that model instead. `dry_run` never uploads.

    With `resume` (a run id under `runs_dir`), continue that run in its own directory: its trained model is
    reused, evaluations already in its eval_raw.json are skipped by the evaluate stage, and the gate (and
    publishing, if requested) run again. The manifest keeps the original stage times and provenance and
    records this invocation under "resumed".
    """
    tracker = tracker or NullTracker()
    if resume is not None:
        if model is not None:
            raise ValueError("resume and model cannot be combined: a resumed run uses its own model")
        run_id = resume
        run_dir = runs_dir / run_id
        manifest = _load_resumable(run_dir, cfg)
        manifest["dry_run"] = dry_run
        resumed = {
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "dry_run": dry_run,
            "previous_finished": manifest.pop("finished", None),
            "provenance": provenance or {},
            "stages": {},
        }
        manifest.setdefault("resumed", []).append(resumed)
        stage_log: dict[str, Any] = resumed["stages"]
    else:
        run_id = make_run_id(cfg)
        run_dir = runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "run_id": run_id,
            "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "config_hash": cfg.config_hash(),
            "eval_fingerprint": cfg.eval_fingerprint(),
            "data": {"imasc_revision": cfg.data.imasc_revision, "fleurs_revision": cfg.data.fleurs_revision},
            "provenance": provenance or {},
            "dry_run": dry_run,
            "stages": {},
        }
        stage_log = manifest["stages"]
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg.model_dump(), sort_keys=False, allow_unicode=True))

    def save() -> None:
        (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str))

    def timed(name: str, fn, *args, **kwargs):
        print(f"[ct] {name} ...", flush=True)
        t0 = time.time()
        out = fn(*args, **kwargs)
        stage_log[name] = {"seconds": round(time.time() - t0, 1)}
        save()
        return out

    with tracker.run(run_id):
        tracker.log_params({"config_hash": cfg.config_hash(), **_flat(cfg.model_dump())})
        tracker.set_tags({"eval_fingerprint": cfg.eval_fingerprint(), "dry_run": str(dry_run), **_flat(provenance)})
        if resume is not None:
            tracker.set_tags({"resumed": "true"})
        save()

        # 1. Train (or take a given model, or the resumed run's model)
        if resume is not None and manifest.get("model_dir") and Path(manifest["model_dir"]).exists():
            # Keep the stored string: the evaluate stage keys finished jobs by this exact path.
            model_dir = Path(manifest["model_dir"])
            stage_log["train"] = {"reused": manifest["model_dir"]}
        elif model is None:
            model_dir = timed("train", stages.train, cfg, run_dir / "train", tracker.trainer_report_to())
        else:
            model_dir = Path(model)
            stage_log["train"] = {"skipped": True, "model": model}
        manifest["model_dir"] = str(model_dir)

        # 2. Find the champion and what of its evaluation can be reused
        champ = timed("champion", stages.champion, cfg.publish.repo_id)
        manifest["champion"] = {"repo_id": champ.repo_id, "revision": champ.revision}
        reuse = _reusable(champ, cfg)
        champ_label = f"{champ.repo_id}@{champ.revision[:7]}" if champ.revision else None
        challenger, base = "challenger", cfg.base_model

        # 3. Evaluate the challenger, plus the champion and zero-shot base model unless reusable
        to_eval = {challenger: str(model_dir)}
        if "base" not in reuse:
            to_eval[base] = base
        if champ_label and "champion" not in reuse:
            to_eval[champ_label] = f"{champ.repo_id}@{champ.revision}"
        results = timed("evaluate", stages.evaluate, to_eval, cfg, run_dir)
        if "base" in reuse:
            results["models"][base] = reuse["base"]
        if champ_label and "champion" in reuse:
            results["models"][champ_label] = reuse["champion"]
        stage_log["evaluate"]["evaluated"] = sorted(to_eval)
        stage_log["evaluate"]["reused"] = sorted(reuse)
        (run_dir / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
        for label, prefix in [(challenger, "challenger"), (base, "base"), (champ_label, "champion")]:
            if label:
                tracker.log_metrics(
                    {f"{prefix}/{k}": v for k, v in scores_for(results, label, cfg.eval.splits).items()}
                )

        # 4. Gate against the champion, or the zero-shot base model when nothing is published yet
        reference = champ_label or base
        decision = decide(results, challenger, reference, cfg.gate)
        manifest["gate"] = {"reference": reference, **asdict(decision)}
        tracker.set_tags({"gate.promote": str(decision.promote), "gate.reference": reference})
        tracker.log_metrics({"gate/promote": float(decision.promote)})
        print(f"[ct] gate: {'PROMOTE' if decision.promote else 'REJECT'} - {decision.reason}", flush=True)
        for check in decision.checks:
            print(f"[ct]   {check}", flush=True)

        # 5. Publish: card and results computed from this run only
        published = None
        pub_results = {
            "fingerprint": cfg.eval_fingerprint(),
            "run_id": run_id,
            "models": {cfg.publish.repo_id: results["models"][challenger], base: results["models"][base]},
        }
        card = render_card(cfg, pub_results, run_id, card_notes, reference)
        (run_dir / "MODEL_CARD.md").write_text(card)
        if decision.promote and not dry_run:
            files = {
                "README.md": card,
                "results.json": json.dumps(pub_results, indent=2, ensure_ascii=False),
                "manifest.json": json.dumps(manifest, indent=2, ensure_ascii=False, default=str),
            }
            published = timed("publish", stages.publish, cfg, model_dir, files, f"Promote {run_id}: {decision.reason}")
            tracker.set_tags({"published": published})
        manifest["published"] = published
        manifest["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        save()
        tracker.log_artifacts(run_dir, exclude=["train"])

    return RunResult(run_id, run_dir, decision, published, manifest)


def render_card(cfg: PipelineConfig, pub_results: dict, run_id: str, notes: list[str] | None, reference: str) -> str:
    from whisper_ml.model_card import render

    t = cfg.train
    lora = (
        f"LoRA (r={t.get('lora_r', 32)}, alpha={t.get('lora_alpha', 64)}), audio encoder "
        + ("frozen" if t.get("freeze_encoder", True) else "trained")
        if t.get("use_lora", True)
        else "full fine-tune"
    )
    training_md = (
        f"- Data: IMaSC (CC-BY-SA-4.0) at commit `{cfg.data.imasc_revision}`; speaker-disjoint splits.\n"
        f"- Method: {lora}; {t.get('max_steps', 2000)} steps, batch {t.get('per_device_batch_size', 16)}, "
        f"lr {t.get('learning_rate', 1e-4)}.\n"
        f"- Trained and gated by the continuous-training pipeline "
        f"(https://github.com/suhail1011/asr-continuous-training), run `{run_id}`; "
        f"`manifest.json` in this repo records the exact inputs."
    )
    against = f"the previously published `{reference}`" if "@" in reference else f"zero-shot `{reference}`"
    gate_note = (
        f"**Promotion gate.** Published because it beat {against} on {cfg.gate.metric.upper()} "
        f"({cfg.gate.split}) with "
        + ("non-overlapping 95% CIs." if cfg.gate.mode == "significant" else f"a margin of {cfg.gate.min_improvement}.")
    )
    return render(
        pub_results,
        cfg.publish.repo_id,
        cfg.base_model,
        cfg.publish.repo_id,
        cfg.base_model,
        notes=[gate_note, *(notes or [])],
        training_md=training_md,
    )


def _flat(d: dict | None, prefix: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in (d or {}).items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flat(v, key + "."))
        else:
            out[key] = str(v)
    return out
