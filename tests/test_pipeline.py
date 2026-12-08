"""The control flow end to end with fake stages: no GPU, datasets or network."""

import json
from pathlib import Path

import pytest
from conftest import entry

from asr_ct.pipeline import Champion, run_pipeline

SPLITS = ["test", "test_fleurs"]


class FakeStages:
    def __init__(self, scores: dict[str, tuple[float, float]], champion: Champion | None = None):
        self.scores = scores  # label -> (test WER, fleurs WER)
        self._champion = champion
        self.evaluated: list[dict] = []
        self.trained = 0
        self.published: list[dict] = []

    def train(self, cfg, out_dir: Path, report_to):
        self.trained += 1
        final = out_dir / "final"
        final.mkdir(parents=True)
        (final / "model.safetensors").write_text("weights")
        return final

    def evaluate(self, models, cfg, work_dir):
        self.evaluated.append(dict(models))
        return {
            "models": {
                label: {"test": entry(self.scores[label][0]), "test_fleurs": entry(self.scores[label][1])}
                for label in models
            }
        }

    def champion(self, repo_id):
        return self._champion or Champion(repo_id)

    def publish(self, cfg, model_dir, files, message):
        self.published.append({"model_dir": model_dir, "files": files, "message": message})
        return "https://hf.co/me/model/commit/123"


def test_first_run_gates_against_base_model_and_publishes(cfg, tmp_path):
    stages = FakeStages({"challenger": (40, 60), "openai/whisper-tiny": (90, 95)})
    res = run_pipeline(cfg, stages, runs_dir=tmp_path, dry_run=False, provenance={"pipeline_commit": "abc"})

    assert stages.trained == 1
    assert set(stages.evaluated[0]) == {"challenger", "openai/whisper-tiny"}
    assert res.decision.promote and res.published
    assert res.manifest["gate"]["reference"] == "openai/whisper-tiny"

    files = stages.published[0]["files"]
    assert set(files) == {"README.md", "results.json", "manifest.json"}
    pub = json.loads(files["results.json"])
    assert pub["fingerprint"] == cfg.eval_fingerprint()
    assert set(pub["models"]) == {"me/model", "openai/whisper-tiny"}  # challenger stored under the repo id
    assert "**this model**" in files["README.md"] and "Promotion gate" in files["README.md"]

    manifest = json.loads((res.run_dir / "manifest.json").read_text())
    assert manifest["provenance"]["pipeline_commit"] == "abc"
    assert manifest["data"]["imasc_revision"] == cfg.data.imasc_revision
    assert (res.run_dir / "config.yaml").exists() and (res.run_dir / "MODEL_CARD.md").exists()


def test_dry_run_never_publishes(cfg, tmp_path):
    stages = FakeStages({"challenger": (40, 60), "openai/whisper-tiny": (90, 95)})
    res = run_pipeline(cfg, stages, runs_dir=tmp_path, dry_run=True)
    assert res.decision.promote and res.published is None and not stages.published


def test_rejected_challenger_is_not_published(cfg, tmp_path):
    stages = FakeStages({"challenger": (89.5, 95), "openai/whisper-tiny": (90, 95)})
    res = run_pipeline(cfg, stages, runs_dir=tmp_path, dry_run=False)
    assert not res.decision.promote and not stages.published


def _published(cfg, fingerprint=None):
    return {
        "fingerprint": fingerprint or cfg.eval_fingerprint(),
        "models": {
            "me/model": {"test": entry(45), "test_fleurs": entry(62)},
            "openai/whisper-tiny": {"test": entry(90), "test_fleurs": entry(95)},
        },
    }


def test_champion_results_are_reused_when_fingerprint_matches(cfg, tmp_path):
    champ = Champion("me/model", "f" * 40, _published(cfg))
    stages = FakeStages({"challenger": (40, 61)}, champ)
    res = run_pipeline(cfg, stages, runs_dir=tmp_path, dry_run=False)

    assert list(stages.evaluated[0]) == ["challenger"]  # nothing else re-evaluated
    assert res.manifest["gate"]["reference"] == "me/model@fffffff"
    assert res.manifest["stages"]["evaluate"]["reused"] == ["base", "champion"]
    assert res.decision.promote


def test_champion_is_re_evaluated_when_eval_setup_changed(cfg, tmp_path):
    champ = Champion("me/model", "f" * 40, _published(cfg, fingerprint="stale"))
    stages = FakeStages({"challenger": (40, 61), "openai/whisper-tiny": (90, 95), "me/model@fffffff": (45, 62)}, champ)
    run_pipeline(cfg, stages, runs_dir=tmp_path)
    assert stages.evaluated[0] == {
        "challenger": str(tmp_path / stages_run_dir(tmp_path) / "train" / "final"),
        "openai/whisper-tiny": "openai/whisper-tiny",
        "me/model@fffffff": "me/model@" + "f" * 40,
    }


def stages_run_dir(tmp_path: Path) -> str:
    return next(p.name for p in tmp_path.iterdir())


def test_given_model_skips_training(cfg, tmp_path):
    stages = FakeStages({"challenger": (40, 60), "openai/whisper-tiny": (90, 95)})
    res = run_pipeline(cfg, stages, runs_dir=tmp_path, model="/models/x")
    assert stages.trained == 0
    assert stages.evaluated[0]["challenger"] == "/models/x"
    assert res.manifest["stages"]["train"] == {"skipped": True, "model": "/models/x"}


def test_fleurs_regression_against_champion_blocks(cfg, tmp_path):
    champ = Champion("me/model", "f" * 40, _published(cfg))
    stages = FakeStages({"challenger": (40, 66)}, champ)  # better on IMaSC, 4 points worse on FLEURS
    res = run_pipeline(cfg, stages, runs_dir=tmp_path, dry_run=False)
    assert not res.decision.promote and "test_fleurs" in res.decision.reason


def test_resume_reuses_model_and_keeps_original_record(cfg, tmp_path):
    scores = {"challenger": (40, 60), "openai/whisper-tiny": (90, 95)}
    first = run_pipeline(cfg, FakeStages(scores), runs_dir=tmp_path, dry_run=True, provenance={"pipeline_commit": "a"})
    original_train = first.manifest["stages"]["train"]

    stages = FakeStages(scores)
    res = run_pipeline(
        cfg, stages, runs_dir=tmp_path, dry_run=False, resume=first.run_id, provenance={"pipeline_commit": "b"}
    )

    assert res.run_id == first.run_id and res.run_dir == first.run_dir
    assert stages.trained == 0  # the first run's model is reused
    assert stages.published and stages.published[0]["model_dir"] == Path(first.manifest["model_dir"])
    # evaluation goes through the stage again (which skips jobs already in the run's eval_raw.json)
    assert set(stages.evaluated[0]) == {"challenger", "openai/whisper-tiny"}
    m = json.loads((first.run_dir / "manifest.json").read_text())
    assert m["stages"]["train"] == original_train and m["provenance"] == {"pipeline_commit": "a"}
    assert m["started"] == first.manifest["started"] and m["dry_run"] is False
    [resumed] = m["resumed"]
    assert resumed["provenance"] == {"pipeline_commit": "b"} and resumed["dry_run"] is False
    assert resumed["previous_finished"] == first.manifest["finished"]
    assert resumed["stages"]["train"] == {"reused": first.manifest["model_dir"]}
    assert "evaluate" in resumed["stages"] and "publish" in resumed["stages"]
    assert json.loads(stages.published[0]["files"]["results.json"])["run_id"] == first.run_id


def test_resume_refuses_a_changed_config(cfg, tmp_path):
    first = run_pipeline(cfg, FakeStages({"challenger": (40, 60), "openai/whisper-tiny": (90, 95)}), runs_dir=tmp_path)
    changed = cfg.model_copy(deep=True)
    changed.train["max_steps"] = 12345
    assert changed.config_hash() != cfg.config_hash()
    with pytest.raises(ValueError, match="config_hash"):
        run_pipeline(changed, FakeStages({}), runs_dir=tmp_path, resume=first.run_id)


def test_resume_needs_an_existing_run_and_no_model(cfg, tmp_path):
    with pytest.raises(ValueError, match="no manifest"):
        run_pipeline(cfg, FakeStages({}), runs_dir=tmp_path, resume="nope")
    with pytest.raises(ValueError, match="cannot be combined"):
        run_pipeline(cfg, FakeStages({}), runs_dir=tmp_path, resume="nope", model="/models/x")
