"""Experiment tracking. MLflow when installed and enabled; otherwise a no-op so the pipeline runs anywhere."""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Protocol


class Tracker(Protocol):
    def run(self, name: str) -> AbstractContextManager: ...
    def log_params(self, params: dict[str, str]) -> None: ...
    def log_metrics(self, metrics: dict[str, float]) -> None: ...
    def set_tags(self, tags: dict[str, str]) -> None: ...
    def log_artifacts(self, path: Path, exclude: list[str] | None = None) -> None: ...
    def trainer_report_to(self) -> list[str]: ...


class NullTracker:
    def run(self, name: str) -> AbstractContextManager:
        return nullcontext()

    def log_params(self, params: dict[str, str]) -> None:
        pass

    def log_metrics(self, metrics: dict[str, float]) -> None:
        pass

    def set_tags(self, tags: dict[str, str]) -> None:
        pass

    def log_artifacts(self, path: Path, exclude: list[str] | None = None) -> None:
        pass

    def trainer_report_to(self) -> list[str]:
        return ["tensorboard"]


class MlflowTracker:  # pragma: no cover - needs mlflow
    """Logs to MLFLOW_TRACKING_URI (default: MLflow's local store). The HF Trainer joins the active run."""

    def __init__(self, experiment: str):
        import mlflow

        self.mlflow = mlflow
        mlflow.set_experiment(experiment)

    def run(self, name: str) -> AbstractContextManager:
        return self.mlflow.start_run(run_name=name)

    def log_params(self, params: dict[str, str]) -> None:
        self.mlflow.log_params({k: v[:500] for k, v in params.items()})

    def log_metrics(self, metrics: dict[str, float]) -> None:
        self.mlflow.log_metrics({k.replace("@", "_"): v for k, v in metrics.items()})

    def set_tags(self, tags: dict[str, str]) -> None:
        self.mlflow.set_tags(tags)

    def log_artifacts(self, path: Path, exclude: list[str] | None = None) -> None:
        for item in sorted(Path(path).iterdir()):
            if item.name in (exclude or []):
                continue
            if item.is_file():
                self.mlflow.log_artifact(str(item))
            else:
                self.mlflow.log_artifacts(str(item), artifact_path=item.name)

    def trainer_report_to(self) -> list[str]:
        return ["mlflow", "tensorboard"]
