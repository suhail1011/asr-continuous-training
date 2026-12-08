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
uv run asr-ct run configs/whisper-small-ml.yaml --resume <run> --publish        # finish/publish a run, reusing its model and evaluations
uv run asr-ct gate runs/<run>/results.json --config configs/whisper-small-ml.yaml  # re-run the gate offline
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db  # browse runs
```

Each run writes `runs/<name>-<UTC time>-<config hash>/` with `config.yaml`, `manifest.json`,
`results.json`, `MODEL_CARD.md` and the trained model.

## Results

First run, 7 Dec 2026: [`Suhail1011/whisper-small-malayalam`](https://huggingface.co/Suhail1011/whisper-small-malayalam)
(run `whisper-small-ml-20261207-163138-1f643b41f29b`, config [`configs/whisper-small-ml.yaml`](configs/whisper-small-ml.yaml),
decoder LoRA r=32 on `openai/whisper-small`, 2000 steps, effective batch 16).

WER / CER in % (Malayalam-normalized), 95% bootstrap confidence intervals over utterances:

| Test set | Model | WER | CER |
|---|---|---|---|
| IMaSC held-out speaker (n=3242) | `openai/whisper-small` zero-shot | 214.13 [200.56–227.65] | 152.08 [146.81–157.42] |
| | **fine-tuned (this run)** | **22.63 [21.91–23.36]** | **3.44 [3.30–3.58]** |
| FLEURS ml_in test, out-of-domain (n=958) | `openai/whisper-small` zero-shot | 338.85 [310.75–369.38] | 165.43 [154.65–178.44] |
| | **fine-tuned (this run)** | **50.21 [48.79–51.60]** | **16.60 [15.49–17.76]** |

Zero-shot whisper-small scores above 100% because it does not write Malayalam: it emits long,
romanized, partly hallucinated text.

- **Gate: PROMOTE.** Nothing was published yet, so the reference was zero-shot `openai/whisper-small`.
  `significant` mode on test WER: the challenger's CI lies entirely below the reference's.
  FLEURS regression check (may lose at most 2 WER points): passed.
- **Run time** on an NVIDIA RTX 1000 Ada Laptop GPU (6 GB): training 55 min (3290 s, including four
  validation passes); evaluation 5.4 h (19397 s), of which ~1.5 h for the fine-tuned model and ~3.9 h
  for the zero-shot reference. Later runs reuse the published reference and champion results
  (same eval fingerprint `ca08f6526a60c7da`), so they only evaluate the challenger.
- **Provenance:** clean tree at pipeline commit `c846650`, pinned IMaSC and FLEURS revisions, base model
  revision, library versions and GPU are in the run's `manifest.json`, which is published with the model.
- **How it was published:** the pipeline ran dry first; the same run was then published with
  `--resume <run> --publish`, which reused its trained model and finished evaluations (no retraining
  or re-evaluation; the gate was re-run and gave the identical decision). The manifest keeps the original
  stage times and records the resume (time, pipeline commit) separately.

### Continuous training in action: a config change promoted by the gate

On 8 Dec 2026 one training setting was changed, `max_steps: 2000 → 3000` (validation WER was still falling
at step 2000), and pushed to `main`. The `Train` workflow ran on the self-hosted runner (the same RTX 1000
Ada laptop), with no manual step:

- The champion `Suhail1011/whisper-small-malayalam@46b5b72` was found on the Hub. Its results and the
  zero-shot reference were **reused** (same eval fingerprint), so only the challenger was evaluated.
- Training took 1 h 42 min (6148 s) and evaluation 1 h 07 min (4005 s), versus 5.4 h of evaluation in
  the first run.
- **Gate: PROMOTE**, and the new model was published as the next revision of the same repo
  ([commit 109bb2e](https://huggingface.co/Suhail1011/whisper-small-malayalam/commit/109bb2e595f28cf70bea3d257d8d7e4dd2e9ffc2)).

| Test set | Champion (2000 steps) | Challenger (3000 steps) |
|---|---|---|
| IMaSC held-out speaker, WER | 22.63 [21.91–23.36] | **18.23 [17.61–18.90]** |
| IMaSC held-out speaker, CER | 3.44 [3.30–3.58] | **2.75 [2.63–2.87]** |
| FLEURS, WER | 50.21 [48.79–51.60] | 50.15 [48.64–51.53] |
| FLEURS, CER | 16.60 [15.49–17.76] | 16.33 [15.11–17.49] |

Test WER: the challenger's CI lies entirely below the champion's (`significant` mode). FLEURS, which the
gate only guards against regression (at most 2 WER points), stayed level.
Run `whisper-small-ml-20261208-172742-9e20fbf6d7d1`, pipeline commit `e6a382c`.

**Fitting into 6 GB.** An earlier dry run (evaluation batch 16, 500 validation clips) slowed down as it
went: validation passes took 11 min, then 66 min, 107 min and 7.5 h, and the zero-shot evaluation was
heading for ~30 h. On Windows/WSL, exceeding VRAM does not fail; it spills into shared system memory.
Measured on 64 test clips, zero-shot whisper-small at evaluation batch 16 needed 6.67 GB (0.11 clips/s);
at batch 4, 2.05 GB (0.37 clips/s). The config now uses evaluation batch 4 and 200 validation clips
(training batch 8 × 2 gradient accumulation); a 60-step pilot confirmed steady validation times before
the full run, and in the full run each validation pass took 4–8 minutes.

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
