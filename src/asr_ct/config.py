"""Pipeline configuration: one YAML file describes a reproducible training run end to end."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import fields
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from whisper_ml.config import TrainConfig

SHA_RE = re.compile(r"^[0-9a-f]{40}$")

# TrainConfig fields a config may set. Paths, hub upload and logging are owned by the pipeline;
# the two sample limits are forwarded to whisper_ml's DataConfig.
_OWNED = {"data", "output_dir", "hub_model_id", "report_to"}
TRAIN_KEYS = {f.name for f in fields(TrainConfig)} - _OWNED | {"max_train_samples", "max_eval_samples"}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DataSection(_Strict):
    """Dataset commits and speaker split. Revisions must be full commit SHAs unless explicitly unpinned."""

    imasc_revision: str | None = None
    fleurs_revision: str | None = None
    test_speakers: list[str] = Field(default_factory=list)
    valid_speakers: list[str] = Field(default_factory=list)
    allow_unpinned: bool = False

    @model_validator(mode="after")
    def _pinned(self) -> DataSection:
        if self.allow_unpinned:
            return self
        for name in ("imasc_revision", "fleurs_revision"):
            value = getattr(self, name)
            if value is None or not SHA_RE.match(value):
                raise ValueError(f"data.{name} must be a 40-character commit SHA (or set data.allow_unpinned: true)")
        return self


class EvalSection(_Strict):
    splits: list[str] = Field(default_factory=lambda: ["test", "test_fleurs"])
    max_samples: int | None = None  # None = full test sets
    batch_size: int = 16


class GateSection(_Strict):
    """When a newly trained model may replace the published one (the champion)."""

    metric: Literal["wer", "cer"] = "wer"
    split: str = "test"
    # significant: the challenger's CI upper bound must be below the champion's CI lower bound.
    # delta: the challenger's point estimate must be at least `min_improvement` points lower.
    mode: Literal["significant", "delta"] = "significant"
    min_improvement: float = 0.0
    # Guardrails on other splits: points of the metric a challenger may lose there, e.g. {"test_fleurs": 2.0}.
    max_regression: dict[str, float] = Field(default_factory=dict)


class PublishSection(_Strict):
    repo_id: str
    private: bool = False

    @field_validator("repo_id")
    @classmethod
    def _repo(cls, v: str) -> str:
        if v.count("/") != 1:
            raise ValueError("publish.repo_id must look like 'owner/name'")
        return v


class PipelineConfig(_Strict):
    name: str
    data: DataSection
    # Overrides for whisper_ml.config.TrainConfig, validated against its fields (see TRAIN_KEYS).
    train: dict[str, Any] = Field(default_factory=dict)
    eval: EvalSection = Field(default_factory=EvalSection)
    gate: GateSection = Field(default_factory=GateSection)
    publish: PublishSection

    @field_validator("train")
    @classmethod
    def _train_keys(cls, v: dict[str, Any]) -> dict[str, Any]:
        unknown = set(v) - TRAIN_KEYS
        if unknown:
            raise ValueError(f"unknown train settings: {sorted(unknown)}; allowed: {sorted(TRAIN_KEYS)}")
        return v

    @model_validator(mode="after")
    def _gate_split_is_evaluated(self) -> PipelineConfig:
        for split in [self.gate.split, *self.gate.max_regression]:
            if split not in self.eval.splits:
                raise ValueError(f"gate uses split '{split}', which is not in eval.splits")
        return self

    @property
    def base_model(self) -> str:
        return self.train.get("base_model", "openai/whisper-large-v3-turbo")

    def eval_fingerprint(self) -> str:
        """Hash of everything that changes test scores. Published results are reused only if it matches."""
        payload = {
            "imasc_revision": self.data.imasc_revision,
            "fleurs_revision": self.data.fleurs_revision,
            "test_speakers": sorted(self.data.test_speakers),
            "valid_speakers": sorted(self.data.valid_speakers),
            "splits": sorted(self.eval.splits),
            "max_samples": self.eval.max_samples,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]

    def config_hash(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()[:12]


def load_config(path: str | Path) -> PipelineConfig:
    return PipelineConfig.model_validate(yaml.safe_load(Path(path).read_text()))
