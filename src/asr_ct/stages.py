"""The real stages: whisper_ml for training and evaluation, the Hugging Face Hub for champion and publishing."""

from __future__ import annotations

import json
from pathlib import Path

from .config import PipelineConfig
from .pipeline import Champion


def data_config(cfg: PipelineConfig, max_eval_samples: int | None, max_train_samples: int | None = None):
    from whisper_ml.data import DataConfig

    return DataConfig(
        imasc_revision=cfg.data.imasc_revision,
        fleurs_revision=cfg.data.fleurs_revision,
        test_speakers=list(cfg.data.test_speakers),
        valid_speakers=list(cfg.data.valid_speakers),
        max_eval_samples=max_eval_samples,
        max_train_samples=max_train_samples,
    )


def train_config(cfg: PipelineConfig, out_dir: Path, report_to: list[str]):
    from whisper_ml.config import TrainConfig

    overrides = dict(cfg.train)
    max_train = overrides.pop("max_train_samples", None)
    max_eval = overrides.pop("max_eval_samples", 500)
    return TrainConfig(
        **overrides,
        output_dir=str(out_dir),
        report_to=report_to,
        data=data_config(cfg, max_eval, max_train),
    )


class HubStages:  # pragma: no cover - needs GPU, datasets and network; exercised by the smoke run
    def __init__(self, token: str | bool | None = None):
        from huggingface_hub import HfApi

        self.api = HfApi(token=token)

    def train(self, cfg: PipelineConfig, out_dir: Path, report_to: list[str]) -> Path:
        from whisper_ml.train import train

        final = out_dir / "final"
        if (final / "config.json").exists():  # a re-run of the same run directory skips finished training
            print(f"[ct] reusing trained model in {final}")
            return final
        return train(train_config(cfg, out_dir, report_to))

    def evaluate(self, models: dict[str, str], cfg: PipelineConfig, work_dir: Path) -> dict:
        from huggingface_hub import snapshot_download
        from whisper_ml.evaluate import run_evaluation

        refs = {}
        for label, ref in models.items():
            if "@" in ref and not Path(ref).exists():  # "owner/name@sha": evaluate that exact revision
                repo, rev = ref.split("@", 1)
                ref = snapshot_download(repo, revision=rev)
            refs[label] = ref
        raw = run_evaluation(
            list(refs.values()),
            data_config(cfg, cfg.eval.max_samples),
            cfg.eval.splits,
            cfg.eval.batch_size,
            work_dir / "eval_raw.json",
        )
        return {"models": {label: raw["models"][ref] for label, ref in refs.items() if ref in raw["models"]}}

    def champion(self, repo_id: str) -> Champion:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

        try:
            info = self.api.model_info(repo_id)
        except RepositoryNotFoundError:
            return Champion(repo_id)
        try:
            path = hf_hub_download(repo_id, "results.json", revision=info.sha, token=self.api.token)
            results = json.loads(Path(path).read_text())
        except EntryNotFoundError:
            results = None
        return Champion(repo_id, info.sha, results)

    def publish(self, cfg: PipelineConfig, model_dir: Path, files: dict[str, str], message: str) -> str:
        from huggingface_hub import CommitOperationAdd

        self.api.create_repo(cfg.publish.repo_id, private=cfg.publish.private, exist_ok=True)
        ops = [
            CommitOperationAdd(str(p.relative_to(model_dir)), str(p))
            for p in sorted(model_dir.rglob("*"))
            if p.is_file() and p.name not in files
        ]
        ops += [CommitOperationAdd(name, text.encode()) for name, text in files.items()]
        commit = self.api.create_commit(cfg.publish.repo_id, operations=ops, commit_message=message[:200])
        return commit.commit_url
