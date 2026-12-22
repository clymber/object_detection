"""
Check release-series updates and migrated notebook settings against RF-DETR 1.12.
"""

import ast
from pathlib import Path

import pytest

from rfdetr_v1_12_pipeline import rfdetr


@pytest.mark.parametrize("installed", ["1.12.0", "1.12.1", "1.12.99"])
def test_runtime_accepts_patch_updates(monkeypatch, installed):
    """
    Accept future stable patches while preserving the exact installed version.
    """
    monkeypatch.setattr(rfdetr, "version", lambda name: installed)
    assert rfdetr.installed_rfdetr_version() == installed


@pytest.mark.parametrize("installed", ["1.11.2", "1.13.0", "1.12.0rc1", "2.0.0"])
def test_runtime_rejects_other_series(monkeypatch, installed):
    """
    Reject releases outside the documented stable 1.12 compatibility range.
    """
    monkeypatch.setattr(rfdetr, "version", lambda name: installed)
    with pytest.raises(RuntimeError, match=installed):
        rfdetr.installed_rfdetr_version()


@pytest.mark.parametrize("size,resolution,number", [
    ("nano", 640, "01"), ("large", 704, "02"),
])
def test_notebook_training_config_matches_upstream(tmp_path, size, resolution, number):
    """
    Validate actual notebook settings with the installed model and training schemas.
    """
    from rfdetr.config import RFDETRLargeConfig, RFDETRNanoConfig, TrainConfig

    source = Path(__file__).parents[1] / "notebooks" / (
        f"nb06.{number}.01-rfdetr_{size}-basketball.py"
    )
    assignments = {}
    for node in ast.walk(ast.parse(source.read_text())):
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in {"DATASET_NAME", "RUN_OVERRIDES"}
        ):
            assignments[node.targets[0].id] = ast.literal_eval(node.value)
    assert assignments["DATASET_NAME"] == "basketball-v0.1.1"
    settings = rfdetr.TrainingSettings(**assignments["RUN_OVERRIDES"])
    assert settings.model_size == size and settings.resolution == resolution
    kwargs = rfdetr.train_kwargs(settings, tmp_path, tmp_path)
    kwargs.pop("device")
    kwargs.pop("resolution")
    train_config = TrainConfig(**kwargs)
    assert train_config.amp_dtype == "fp16"
    assert train_config.multi_scale == "off"
    config_type = RFDETRNanoConfig if size == "nano" else RFDETRLargeConfig
    model_config = config_type(resolution=resolution)
    assert model_config.positional_encoding_size == resolution // 16
    if size == "large":
        assert model_config.pretrain_weights == "rf-detr-large-2026.pth"
    assert rfdetr.SOURCE_NOTEBOOKS[settings.model_name] == source.with_suffix(
        ".ipynb"
    ).name


def test_amp_can_be_disabled_in_training(tmp_path):
    """
    Use TrainConfig's explicit full-precision control when AMP is disabled.
    """
    from rfdetr.config import TrainConfig

    kwargs = rfdetr.train_kwargs(
        rfdetr.TrainingSettings(amp=False), tmp_path, tmp_path
    )
    kwargs.pop("device")
    kwargs.pop("resolution")
    assert TrainConfig(**kwargs).amp_dtype is None
