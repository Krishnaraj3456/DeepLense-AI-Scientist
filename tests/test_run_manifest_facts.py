import os
import platform
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from dlens.schemas._downstream import TrainResult
from dlens.schemas._experiment import ExperimentRun, ExperimentState
from dlens.schemas._model_design import ArchFamily, ArchitectureSpec, TrainingConfig
from dlens.tools import _provenance, _run_manifest

MODEL = ArchitectureSpec(
    name="tiny",
    family=ArchFamily.CNN,
    input_shape=(64, 64),
    channels=1,
    num_classes=3,
)
CONFIG = TrainingConfig(
    loss="cross_entropy",
    optimizer="adamw",
    learning_rate=1e-3,
    batch_size=8,
    epochs=1,
)


def _finished_run(tmp_path: Path, device: str) -> ExperimentState:
    """Build a minimal completed run on a given device."""
    provenance = _provenance.make_provenance(
        backend="torch",
        device=device,
        seed=0,
        architecture=MODEL,
        training_config=CONFIG,
    )
    trained = TrainResult(
        run_id="r0",
        weights_path=str(tmp_path / "w.pt"),
        backend="torch",
        num_classes=3,
        metrics={"accuracy": 0.9},
        provenance=provenance,
    )
    return ExperimentState(
        hypothesis="example",
        runs=[ExperimentRun(iteration=0, train_result=trained)],
    )


@pytest.fixture
def manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Build a run manifest on a pretend computer so results never vary."""
    monkeypatch.setattr(platform, "platform", lambda: "Linux-6.8-x86_64")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(platform, "processor", lambda: "Example CPU")
    monkeypatch.setattr(os, "cpu_count", lambda: 12)
    monkeypatch.setattr(_run_manifest, "_git_commit", lambda: "a" * 40)
    monkeypatch.setattr(_run_manifest, "_git_dirty", lambda: True)
    monkeypatch.setattr(
        _run_manifest,
        "_collect_software_versions",
        lambda: {"python": "3.12.1", "torch": "2.5.0"},
    )

    state = _finished_run(tmp_path, device="cuda")
    return _run_manifest.build_run_manifest(
        manifest_path=tmp_path / "run_manifest.json",
        state=state,
    )


def test_created_at_is_utc(manifest):
    parsed = datetime.fromisoformat(manifest.created_at)
    assert parsed.utcoffset() == timedelta(0)


@pytest.mark.parametrize(
    ("fact_name", "getter", "expected"),
    [
        ("git_commit", lambda m: m.git_commit, "a" * 40),
        ("git_dirty", lambda m: m.git_dirty, True),
        ("software_versions", lambda m: m.software_versions, {"python": "3.12.1", "torch": "2.5.0"}),
        ("platform", lambda m: m.hardware.platform, "Linux-6.8-x86_64"),
        ("machine", lambda m: m.hardware.machine, "x86_64"),
        ("processor", lambda m: m.hardware.processor, "Example CPU"),
        ("cpu_count", lambda m: m.hardware.cpu_count, 12),
        ("device", lambda m: m.hardware.device, "cuda"),
    ],
)
def test_manifest_records_fact(manifest, fact_name, getter, expected):
    assert getter(manifest) == expected, f"Expected {fact_name} to be {expected!r}"