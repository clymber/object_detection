"""
Load local notebook preferences and discover the optional FFprobe executable.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

from dataset_builder.config import (
    DATA_ROOT,
    OUTPUT_ROOT,
    SUBPROJECT_ROOT,
    WORKSPACE_ROOT,
)
from dataset_builder.cvat_review_export import TagFilter
from dataset_builder.cvat_video_layout import next_dataset_version

_ENVIRONMENT_KEYS = {
    "project_id": "CVAT_PROJECT_ID",
    "dataset_name": "CVAT_DATASET_NAME",
    "version": "CVAT_DATASET_VERSION",
    "video_dir": "CVAT_VIDEO_DIR",
    "snapshot_dir": "CVAT_REVIEW_SNAPSHOT",
    "ffprobe": "CVAT_FFPROBE",
}
_STRING_LIST_KEYS = {"required_tags", "any_tags", "excluded_tags", "object_labels"}
_PATH_KEYS = {"login_file", "exports_root", "cache_root"}


@dataclass(frozen=True)
class CvatExportSettings:
    """
    Retain validated, resolved settings for the reviewed-frame export workflow.
    """

    settings_file: Path
    project_id: int
    dataset_name: str
    version: str
    video_dir: Path
    exports_root: Path
    cache_root: Path
    login_file: Path
    snapshot_dir: Path | None
    ffprobe: str
    task_ids: tuple[int, ...] | None
    object_labels: tuple[str, ...] | None
    rule: TagFilter

    def summary(self) -> dict:
        """
        Show resolved selection and destination values without reading credentials.
        """
        result = asdict(self)
        result.pop("rule")
        result["tag_filter"] = self.rule.to_dict()
        result["dataset_root"] = self.exports_root / self.dataset_name
        result["release_dir"] = (
            self.exports_root / self.dataset_name / f"v{self.version}"
        )
        return result


def read_export_settings(path: Path, *, use_environment: bool = False) -> dict:
    """
    Read optional TOML defaults, applying environment overrides only when enabled.
    """
    path = Path(path)
    settings = {}
    if path.exists():
        try:
            with path.open("rb") as stream:
                settings = tomllib.load(stream)
        except (OSError, ValueError):
            raise ValueError(
                "Cannot read CVAT export settings; require valid TOML"
            ) from None
    allowed = set(_ENVIRONMENT_KEYS) | _STRING_LIST_KEYS | _PATH_KEYS | {"task_ids"}
    if set(settings) - allowed:
        raise ValueError("Unknown CVAT export settings; see .cvat_export.toml.example")
    if use_environment:
        for key, name in _ENVIRONMENT_KEYS.items():
            if value := os.environ.get(name):
                if key == "project_id":
                    try:
                        value = int(value)
                    except ValueError:
                        raise ValueError(
                            "CVAT_PROJECT_ID must be a positive integer"
                        ) from None
                settings[key] = value
    for key, value in settings.items():
        if key == "project_id":
            if type(value) is not int or value <= 0:
                raise ValueError("project_id must be a positive CVAT project number")
        elif key in _STRING_LIST_KEYS or key == "task_ids":
            if not isinstance(value, list):
                raise ValueError(f"{key} must be an array")
            if key == "task_ids":
                valid = all(type(item) is int and item > 0 for item in value)
            else:
                valid = all(isinstance(item, str) and item.strip() for item in value)
            if not valid or len(set(value)) != len(value):
                raise ValueError(f"{key} must contain distinct valid values")
        elif not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a nonempty string")
    return settings


def _settings_path(value: str | Path) -> Path:
    """
    Resolve a configured path independently of the notebook's working directory.
    """
    path = Path(value).expanduser()
    return (path if path.is_absolute() else WORKSPACE_ROOT / path).resolve()


def load_export_settings(path: Path | None = None) -> CvatExportSettings:
    """
    Load all notebook options from TOML and resolve automatic versions and paths.
    """
    path = _settings_path(path or SUBPROJECT_ROOT / "notebooks/.cvat_export.toml")
    values = read_export_settings(
        path, use_environment=os.environ.get("CVAT_USE_ENVIRONMENT") == "1"
    )
    if "project_id" not in values:
        raise ValueError(
            "Set project_id in .cvat_export.toml; see .cvat_export.toml.example"
        )
    dataset_name = values.get("dataset_name", "reviewed_video")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", dataset_name):
        raise ValueError(
            "dataset_name must use letters, numbers, hyphens, or underscores"
        )

    def configured_path(key: str, default: Path) -> Path:
        """
        Interpret auto as the runtime default or resolve an explicit workspace path.
        """
        value = values.get(key, "auto")
        return default if value == "auto" else _settings_path(value)

    exports_root = configured_path("exports_root", DATA_ROOT / "cvat/exports")
    version = values.get("version", "auto")
    if version == "auto":
        version = next_dataset_version(exports_root / dataset_name)
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError('version must be "auto" or a version such as "0.0.1"')
    rule = TagFilter(
        frozenset(values.get("required_tags", ["reviewed"])),
        frozenset(values.get("any_tags", [])),
        frozenset(values.get("excluded_tags", [])),
    )
    if not rule.required and not rule.any_of:
        raise ValueError("Set at least one required_tags or any_tags value")
    ffprobe = values.get("ffprobe", "auto")
    if ffprobe == "auto":
        ffprobe = None
    elif "/" in ffprobe or "\\" in ffprobe:
        ffprobe = _settings_path(ffprobe)
    return CvatExportSettings(
        settings_file=path,
        project_id=values["project_id"],
        dataset_name=dataset_name,
        version=version,
        video_dir=configured_path("video_dir", DATA_ROOT / "sources/downloads"),
        exports_root=exports_root,
        cache_root=configured_path(
            "cache_root", OUTPUT_ROOT / "dataset/cvat_review_exports"
        ),
        login_file=configured_path(
            "login_file", SUBPROJECT_ROOT / "notebooks/.cvat_login"
        ),
        snapshot_dir=(
            None
            if values.get("snapshot_dir", "auto") == "auto"
            else _settings_path(values["snapshot_dir"])
        ),
        ffprobe=find_ffprobe(ffprobe),
        task_ids=tuple(values.get("task_ids", [])) or None,
        object_labels=tuple(values.get("object_labels", [])) or None,
        rule=rule,
    )


def find_ffprobe(configured: str | Path | None = None) -> str:
    """
    Find FFprobe in the kernel environment, PATH, or standard macOS install paths.
    """
    if configured is not None:
        executable = shutil.which(str(configured))
        if executable:
            return executable
        raise FileNotFoundError(
            "Configured FFprobe was not found; check ffprobe in TOML"
        )
    candidates = [str(Path(sys.executable).parent / "ffprobe"), "ffprobe"]
    if sys.platform == "darwin":
        candidates.extend(["/opt/homebrew/bin/ffprobe", "/usr/local/bin/ffprobe"])
    for candidate in candidates:
        if executable := shutil.which(candidate):
            return executable
    raise FileNotFoundError(
        "FFprobe was not found. Refresh the dataset environment or set ffprobe "
        "in .cvat_export.toml."
    )
