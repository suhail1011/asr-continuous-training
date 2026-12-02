# asr-continuous-training

[![CI](https://github.com/suhail1011/asr-continuous-training/actions/workflows/ci.yml/badge.svg)](https://github.com/suhail1011/asr-continuous-training/actions/workflows/ci.yml)

A continuous-training pipeline for Whisper. One YAML file describes a run; the pipeline trains,
evaluates against whatever is currently published, and uploads the new model with a generated
model card **only if a statistical gate says it is better**. Every run leaves a manifest of the
exact data, code and library versions that produced it.

Demonstrated on Malayalam speech recognition with
[whisper-malayalam](https://github.com/suhail1011/whisper-malayalam) as the training/evaluation
library, on a 6 GB laptop GPU.

```mermaid
flowchart LR
    C[config.yaml<br/>pinned dataset SHAs] --> T[train<br/>whisper_ml.train]
    T --> E[evaluate<br/>challenger + reference]
    H[(HF Hub<br/>champion + results.json)] -->|reuse if eval<br/>fingerprint matches| E
    E --> G{gate<br/>CIs separate?<br/>no regression?}
    G -->|promote| P[publish<br/>weights, card,<br/>results, manifest]
    G -->|reject| R[keep champion]
    P --> H
    T & E & G -.-> M[(MLflow)]
```

## What each part does

| Concern | How |
|---|---|
| **Data versioning** | Datasets are pinned to Hugging Face commit SHAs in the config. A config without full SHAs is rejected unless it sets `allow_unpinned: true`. |
| **Config** | Pydantic-validated YAML. Training settings are checked against `whisper_ml.TrainConfig`, so a typo such as `learning_rat` fails before any GPU time is spent. |
| **Tracked runs** | MLflow: the whole config as params, the Trainer's loss and validation metrics, per-split WER/CER with CIs for every model evaluated, the gate decision, and the run directory as artifacts. |
| **Eval gate** | The challenger must beat the reference on the gate split with **non-overlapping 95% bootstrap CIs** (or by a fixed margin in `delta` mode) and may not regress on guardrail splits beyond a set number of points. The reference is the published champion, or the zero-shot base model on the first run. |
| **Eval caching** | Published `results.json` carries an *eval fingerprint* (dataset SHAs, speakers, splits, sample limit). When it matches, the champion's and base model's scores are reused instead of re-evaluated; when anything that affects scores changes, they are recomputed. |
| **Publishing** | On promotion: merged weights, a model card rendered only from this run's `results.json`, the results and the manifest, in one Hub commit. Runs are dry by default; uploading needs `--publish`. |
| **Provenance** | `manifest.json` per run: pipeline commit (and whether the tree was dirty), whisper-malayalam commit, torch/transformers/peft/datasets versions, GPU, base-model revision, stage timings, CI run URL. |

## Usage

```bash
uv sync --extra train                      # GPU stack; `uv sync` alone is enough for the tests
uv run asr-ct validate configs/whisper-small-ml.yaml
uv run asr-ct run configs/smoke.yaml       # whisper-tiny end to end in ~2 minutes, dry run
uv run asr-ct run configs/whisper-small-ml.yaml            # train, evaluate, gate; uploads nothing
uv run asr-ct run configs/whisper-small-ml.yaml --publish  # upload if the gate promotes
uv run asr-ct run configs/whisper-small-ml.yaml --model runs/<run>/train/final   # gate an existing model
uv run asr-ct gate runs/<run>/results.json --config configs/whisper-small-ml.yaml  # re-run the gate offline
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db  # browse runs
```

Each run writes `runs/<name>-<UTC time>-<config hash>/` with `config.yaml`, `manifest.json`,
`results.json`, `MODEL_CARD.md` and the trained model.

## Results

_Filled in from the first whisper-small run._

## CI/CD

- **`ci.yml`** (GitHub-hosted, every push and PR): ruff, the test suite and config validation.
  The pipeline's stages are injected, so the tests cover the full control flow (first run, reuse
  of published results, re-evaluation after a data change, dry runs, rejections, guardrails)
  without a GPU, datasets or network.
- **`train.yml`** (self-hosted GPU runner): runs on manual dispatch, or on a push to `main` that
  changes a config. On a push, the gate decides what is published.

### Self-hosted runner on a public repo

A pull request from a fork runs the PR's own version of the workflow files, so it could point a
job at a self-hosted runner. This repo therefore:

- triggers the GPU workflow only on `workflow_dispatch` and pushes to `main` (no `pull_request`),
- runs everything triggered by PRs on GitHub-hosted runners,
- requires maintainer approval before workflows from any outside contributor run.

Runner setup: register it with the labels `self-hosted, linux, gpu`, preferably as a dedicated
low-privilege user, and add an `HF_TOKEN` repository secret (a fine-grained token with write
access to the target model repo only). Runs and the MLflow store live in `~/asr-ct`, outside the
workspace that `actions/checkout` cleans; override with the `CT_HOME` or `MLFLOW_TRACKING_URI`
repository variables.

## Layout

| Path | What |
|---|---|
| `src/asr_ct/config.py` | Pipeline config, pin checks, config hash and eval fingerprint |
| `src/asr_ct/gate.py` | The promotion decision (pure functions) |
| `src/asr_ct/pipeline.py` | Stage orchestration, manifest, model card |
| `src/asr_ct/stages.py` | Real stages: whisper_ml training/evaluation, Hub champion lookup and upload |
| `src/asr_ct/tracking.py` | MLflow tracker and a no-op fallback |
| `src/asr_ct/provenance.py` | Code, library, hardware and CI provenance |
| `configs/` | `whisper-small-ml.yaml` (6 GB GPU) and `smoke.yaml` |

## License

MIT
