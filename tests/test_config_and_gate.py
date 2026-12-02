from pathlib import Path

import pytest
from conftest import entry, results
from pydantic import ValidationError

from asr_ct.cli import main
from asr_ct.config import GateSection, PipelineConfig, load_config
from asr_ct.gate import decide

CONFIGS = sorted(Path(__file__).parents[1].joinpath("configs").glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_shipped_configs_are_valid(path):
    cfg = load_config(path)
    assert cfg.data.imasc_revision and not cfg.data.allow_unpinned


def test_unpinned_revision_is_rejected(cfg_dict):
    cfg_dict["data"]["imasc_revision"] = "main"
    with pytest.raises(ValidationError, match="commit SHA"):
        PipelineConfig.model_validate(cfg_dict)
    cfg_dict["data"]["allow_unpinned"] = True
    PipelineConfig.model_validate(cfg_dict)


def test_unknown_train_setting_is_rejected(cfg_dict):
    cfg_dict["train"]["learning_rat"] = 1e-3
    with pytest.raises(ValidationError, match="learning_rat"):
        PipelineConfig.model_validate(cfg_dict)


def test_pipeline_owned_train_settings_are_rejected(cfg_dict):
    cfg_dict["train"]["output_dir"] = "/tmp/x"
    with pytest.raises(ValidationError, match="output_dir"):
        PipelineConfig.model_validate(cfg_dict)


def test_gate_split_must_be_evaluated(cfg_dict):
    cfg_dict["eval"] = {"splits": ["test"]}
    with pytest.raises(ValidationError, match="test_fleurs"):
        PipelineConfig.model_validate(cfg_dict)


def test_fingerprint_tracks_eval_inputs_only(cfg_dict):
    base = PipelineConfig.model_validate(cfg_dict)
    cfg_dict["train"]["max_steps"] = 99  # training change: same eval setup
    assert PipelineConfig.model_validate(cfg_dict).eval_fingerprint() == base.eval_fingerprint()
    assert PipelineConfig.model_validate(cfg_dict).config_hash() != base.config_hash()
    cfg_dict["data"]["imasc_revision"] = "c" * 40
    assert PipelineConfig.model_validate(cfg_dict).eval_fingerprint() != base.eval_fingerprint()


def test_significant_gate_needs_separated_cis():
    gate = GateSection()
    clear = results(new={"test": entry(40)}, old={"test": entry(45)})
    overlap = results(new={"test": entry(44)}, old={"test": entry(45)})
    assert decide(clear, "new", "old", gate).promote
    d = decide(overlap, "new", "old", gate)
    assert not d.promote and "overlap" in d.checks[0]


def test_delta_gate_uses_min_improvement():
    gate = GateSection(mode="delta", min_improvement=2.0)
    assert decide(results(new={"test": entry(42.5)}, old={"test": entry(45)}), "new", "old", gate).promote
    assert not decide(results(new={"test": entry(43.5)}, old={"test": entry(45)}), "new", "old", gate).promote


def test_regression_guardrail_blocks_promotion():
    gate = GateSection(max_regression={"test_fleurs": 2.0})
    ok = results(new={"test": entry(40), "test_fleurs": entry(61.5)}, old={"test": entry(45), "test_fleurs": entry(60)})
    bad = results(new={"test": entry(40), "test_fleurs": entry(63)}, old={"test": entry(45), "test_fleurs": entry(60)})
    assert decide(ok, "new", "old", gate).promote
    d = decide(bad, "new", "old", gate)
    assert not d.promote and "test_fleurs" in d.reason


def test_gate_on_cer():
    gate = GateSection(metric="cer")
    r = results(new={"test": entry(50, cer=5)}, old={"test": entry(40, cer=9)})
    assert decide(r, "new", "old", gate).promote  # better CER even though WER is worse


def test_missing_scores_raise():
    with pytest.raises(ValueError, match="no wer"):
        decide(results(new={"test": entry(40)}), "new", "old", GateSection())


def test_cli_validate_and_gate(tmp_path, capsys):
    import json

    assert main(["validate", str(CONFIGS[0])]) == 0
    assert "eval_fingerprint=" in capsys.readouterr().out
    r = results(
        challenger={"test": entry(40), "test_fleurs": entry(60)},
        **{"openai/whisper-small": {"test": entry(90), "test_fleurs": entry(95)}},
    )
    path = tmp_path / "results.json"
    path.write_text(json.dumps(r))
    small = next(p for p in CONFIGS if p.name == "whisper-small-ml.yaml")
    assert main(["gate", str(path), "--config", str(small)]) == 0
    assert capsys.readouterr().out.startswith("PROMOTE")
