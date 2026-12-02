"""What produced a run: code commits, library versions, hardware and the CI job, for the manifest."""

from __future__ import annotations

import json
import os
import subprocess
from importlib import metadata


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def installed_commit(dist: str) -> str | None:
    """Commit of a package installed from git (PEP 610 direct_url.json), or its version."""
    try:
        d = metadata.distribution(dist)
    except metadata.PackageNotFoundError:
        return None
    raw = d.read_text("direct_url.json")
    if raw:
        info = json.loads(raw)
        if "vcs_info" in info:
            return info["vcs_info"].get("commit_id")
        if info.get("dir_info", {}).get("editable"):
            return f"editable:{info.get('url')}"
    return d.version


def collect(base_model: str | None = None) -> dict:
    out: dict = {
        "pipeline_commit": _git("rev-parse", "HEAD"),
        "pipeline_dirty": bool(_git("status", "--porcelain")),
        "whisper_malayalam": installed_commit("whisper-malayalam"),
    }
    for lib in ("torch", "transformers", "peft", "datasets"):
        try:
            out[lib] = metadata.version(lib)
        except metadata.PackageNotFoundError:
            pass
    try:  # pragma: no cover - depends on hardware
        import torch

        if torch.cuda.is_available():
            out["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    if base_model:
        try:  # pragma: no cover - network
            from huggingface_hub import HfApi

            out["base_model_revision"] = HfApi().model_info(base_model).sha
        except Exception as exc:  # provenance must never fail a run
            out["base_model_revision"] = f"unresolved: {type(exc).__name__}"
    if os.environ.get("GITHUB_RUN_ID"):
        out["ci_run"] = (
            f"{os.environ.get('GITHUB_SERVER_URL')}/{os.environ.get('GITHUB_REPOSITORY')}"
            f"/actions/runs/{os.environ['GITHUB_RUN_ID']}"
        )
    return out
