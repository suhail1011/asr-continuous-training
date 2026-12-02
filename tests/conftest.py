from __future__ import annotations

import pytest

from asr_ct.config import PipelineConfig

SHA_A = "a" * 40
SHA_B = "b" * 40


def entry(wer: float, half_width: float = 1.0, cer: float | None = None) -> dict:
    """One split's results in whisper_ml.evaluate's format."""

    def r(v: float) -> dict:
        return {"value": v, "low": v - half_width, "high": v + half_width, "n_utterances": 100}

    scores = {"wer": r(wer), "cer": r(cer if cer is not None else wer / 5)}
    return {"n": 100, "scores": {"malayalam": scores, "raw": scores, "whisper_basic": scores}, "examples": []}


def results(**models: dict) -> dict:
    return {"models": models}


@pytest.fixture
def cfg_dict() -> dict:
    return {
        "name": "t",
        "data": {"imasc_revision": SHA_A, "fleurs_revision": SHA_B, "test_speakers": ["V"], "valid_speakers": ["S"]},
        "train": {"base_model": "openai/whisper-tiny", "max_steps": 10},
        "gate": {"max_regression": {"test_fleurs": 2.0}},
        "publish": {"repo_id": "me/model"},
    }


@pytest.fixture
def cfg(cfg_dict) -> PipelineConfig:
    return PipelineConfig.model_validate(cfg_dict)
