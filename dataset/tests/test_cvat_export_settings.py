"""
Check saved local export preferences, intentional overrides, and tool discovery.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from dataset_builder.config import WORKSPACE_ROOT
from dataset_builder.cvat_export_settings import (
    find_ffprobe,
    load_export_settings,
    read_export_settings,
)
from dataset_builder.cvat_video_layout import next_dataset_version


def test_saved_preferences_ignore_stale_environment_unless_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Keep an interactive run on its saved project despite stale shell settings.
    """
    path = tmp_path / ".cvat_export.toml"
    path.write_text('project_id = 23\ndataset_name = "sports_videos"\n')
    monkeypatch.setenv("CVAT_PROJECT_ID", "99")
    monkeypatch.setenv("CVAT_DATASET_NAME", "automated_export")
    assert read_export_settings(path) == {
        "project_id": 23,
        "dataset_name": "sports_videos",
    }
    assert read_export_settings(path, use_environment=True) == {
        "project_id": 99,
        "dataset_name": "automated_export",
    }
    assert read_export_settings(tmp_path / "missing.toml") == {}


@pytest.mark.parametrize(
    "contents",
    [
        "project_id = true",
        'project_id = "23"',
        'dataset_name = ""',
        "unknown = 1",
        "task_ids = [true]",
        "task_ids = [12, 12]",
        'required_tags = "reviewed"',
        'object_labels = ["ball", "ball"]',
        '[video_ids]\n12 = "custom_name"',
    ],
)
def test_invalid_preferences_stop_before_selecting_a_project(
    tmp_path: Path, contents: str
) -> None:
    """
    Refuse ambiguous project types and unknown or empty preferences.
    """
    path = tmp_path / ".cvat_export.toml"
    path.write_text(contents)
    with pytest.raises(ValueError):
        read_export_settings(path)


def test_toml_controls_version_filters_selection_and_workspace_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Apply the complete export configuration without notebook edits or cwd assumptions.
    """
    executable = tmp_path / "ffprobe"
    executable.write_text("#!/bin/sh\n")
    executable.chmod(0o755)
    exports = tmp_path / "exports"
    (exports / "sports_videos/v0.0.1").mkdir(parents=True)
    path = tmp_path / ".cvat_export.toml"
    path.write_text(
        'project_id = 23\ndataset_name = "sports_videos"\nversion = "auto"\n'
        'video_dir = "data/sources/videos"\n'
        f'exports_root = "{exports.as_posix()}"\n'
        f'ffprobe = "{executable.as_posix()}"\n'
        'snapshot_dir = "outputs/saved_snapshot"\n'
        'required_tags = ["reviewed", "corrected"]\n'
        'any_tags = ["negative", "false_negative"]\n'
        'excluded_tags = ["needs_review"]\n'
        'task_ids = [12, 15]\nobject_labels = ["basketball", "football"]\n'
    )
    monkeypatch.delenv("CVAT_USE_ENVIRONMENT", raising=False)
    monkeypatch.chdir(tmp_path)
    config = load_export_settings(path)
    assert config.version == "0.0.2"
    assert config.task_ids == (12, 15)
    assert config.object_labels == ("basketball", "football")
    assert config.video_dir == WORKSPACE_ROOT / "data/sources/videos"
    assert config.snapshot_dir == WORKSPACE_ROOT / "outputs/saved_snapshot"
    assert config.rule.matches({"reviewed", "corrected", "negative"})
    assert not config.rule.matches({"reviewed", "negative"})
    assert not config.rule.matches(
        {"reviewed", "corrected", "negative", "needs_review"}
    )
    assert config.summary()["release_dir"] == exports / "sports_videos/v0.0.2"
    assert not (exports / "sports_videos/v0.0.2").exists()


def test_empty_tag_rule_cannot_export_unreviewed_frames(tmp_path: Path) -> None:
    """
    Reject a configuration that would implicitly approve every frame.
    """
    path = tmp_path / ".cvat_export.toml"
    path.write_text("project_id = 23\nrequired_tags = []\nany_tags = []\n")
    with pytest.raises(ValueError, match="at least one required_tags or any_tags"):
        load_export_settings(path)


def test_next_version_orders_numeric_versions_and_leaves_releases_untouched(
    tmp_path: Path,
) -> None:
    """
    Suggest a free patch version while ignoring media and incomplete export stages.
    """
    root = tmp_path / "sports_videos"
    assert next_dataset_version(root) == "0.0.1"
    root.mkdir()
    (root / "v0.0.1").mkdir()
    assert next_dataset_version(root) == "0.0.2"
    for name in ("videos", "v0.1.2", "v0.1.10", ".v0.1.99_temporary"):
        (root / name).mkdir()
    (root / "v99.0.0").write_text("a file, not a version directory")
    before = sorted(path.name for path in root.iterdir())
    assert next_dataset_version(root) == "0.1.11"
    assert before == sorted(path.name for path in root.iterdir())


def test_ffprobe_uses_kernel_environment_without_requiring_path_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Find the owning environment's executable even when Jupyter has an empty PATH.
    """
    directory = tmp_path / "bin"
    directory.mkdir()
    executable = directory / "ffprobe"
    executable.write_text("#!/bin/sh\n")
    executable.chmod(0o755)
    monkeypatch.setattr(
        "dataset_builder.cvat_export_settings.sys.executable", str(directory / "python")
    )
    monkeypatch.setenv("PATH", "")
    assert find_ffprobe() == str(executable)
    with pytest.raises(FileNotFoundError, match="Configured FFprobe"):
        find_ffprobe(directory / "missing")
