"""
Check frame selection, review metadata, immutable releases, and private login files.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from detection_common.utils.digest import file_digest
from detection_common.utils.json_io import read_json, write_json

from dataset_builder.cvat_review_export import (
    CvatExportClient,
    CvatLogin,
    TagFilter,
    TaskSource,
    export_reviewed_dataset,
    read_login,
    selection_summary,
    snapshot_detection_labels,
    snapshot_sources,
)


@pytest.fixture
def snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path, Path]:
    """
    Supply sparse approval tags, negatives, corrected boxes, and overlapping frame IDs.
    """
    source = tmp_path / "snapshot"
    videos = tmp_path / "source_videos"
    source.mkdir()
    videos.mkdir()
    tasks = []
    for task_id, count in [(6, 5), (7, 2), (8, 1)]:
        filename = f"video_{task_id}.mp4"
        (videos / filename).write_bytes(f"original-video-{task_id}".encode())
        root = ET.Element("annotations")
        ET.SubElement(root, "version").text = "1.1"
        meta = ET.SubElement(root, "meta")
        task = ET.SubElement(meta, "task")
        ET.SubElement(task, "id").text = str(task_id)
        ET.SubElement(task, "size").text = str(count)
        labels = ET.SubElement(task, "labels")
        for name, kind in [
            ("basketball", "rectangle"),
            ("reviewed", "tag"),
            ("negative", "tag"),
            ("corrected", "tag"),
            ("needs_review", "tag"),
            ("false_negative", "tag"),
        ]:
            label = ET.SubElement(labels, "label")
            ET.SubElement(label, "name").text = name
            ET.SubElement(label, "type").text = kind
        for frame in range(count):
            image = ET.SubElement(
                root,
                "image",
                {
                    "id": str(frame),
                    "name": f"frame_{frame:06d}.PNG",
                    "width": "64",
                    "height": "32",
                },
            )
            if task_id == 8:
                continue
            tags = {"reviewed"} if frame != 2 else {"corrected"}
            if frame == 0:
                tags.add("negative")
            if frame == 1:
                tags.add("corrected")
            if frame == 3:
                tags.add("false_negative")
            if frame == 4:
                tags.add("needs_review")
            for name in sorted(tags):
                tag = ET.SubElement(image, "tag", {"label": name, "source": "manual"})
                if name == "reviewed":
                    ET.SubElement(
                        tag, "attribute", {"name": "note"}
                    ).text = "Checked & approved"
            if frame:
                box = ET.SubElement(
                    image,
                    "box",
                    {
                        "label": "basketball",
                        "xtl": "5.5",
                        "ytl": "4",
                        "xbr": "20.5",
                        "ybr": "25",
                        "occluded": "1",
                        "track_id": "77",
                    },
                )
                ET.SubElement(
                    box, "attribute", {"name": "comment"}
                ).text = "Corrected & saved"
        xml = source / f"task_{task_id}.xml"
        ET.ElementTree(root).write(xml, encoding="utf-8", xml_declaration=True)
        tasks.append(
            {
                "task_id": task_id,
                "video_id": f"project_2_task_{task_id}",
                "filename": filename,
                "split": "train" if task_id == 6 else "test",
                "task_name": str(task_id),
                "width": 64,
                "height": 32,
                "size": count,
                "updated_date": "2026-12-02T00:00:00Z",
                "xml_path": xml.name,
                "xml_sha256": file_digest(xml),
            }
        )
    write_json(
        source / "snapshot.json",
        {
            "schema_version": 1,
            "status": "completed",
            "base_url": "http://localhost:8080",
            "project_id": 2,
            "created_at": "2026-12-02T00:00:00Z",
            "cvat_version": "2.84.0",
            "tasks": tasks,
        },
    )

    def probe(path: Path, executable: str) -> dict:
        """
        Isolate frame filtering tests from codec dependencies.
        """
        task_id = int(path.stem.split("_")[-1])
        return {
            "width": 64,
            "height": 32,
            "fps": 30,
            "frames": next(
                task["size"] for task in tasks if task["task_id"] == task_id
            ),
        }

    monkeypatch.setattr("dataset_builder.cvat_review_export._probe_video", probe)
    return source, videos, tmp_path / "exports"


def test_notebook_refreshes_cached_helpers_before_exporting(
    snapshot: tuple[Path, Path, Path],
) -> None:
    """
    Run the notebook entry cells with stale imports in an isolated kernel process.
    """
    source, videos, exports = snapshot
    notebook = (
        Path(__file__).resolve().parents[1]
        / "notebooks/nb01.08-export_reviewed_cvat_dataset.py"
    )
    script = textwrap.dedent(
        """
        import json
        import sys
        from pathlib import Path
        from types import SimpleNamespace

        import dataset_builder.cvat_export_settings as settings
        import dataset_builder.cvat_review_export as review
        import dataset_builder.cvat_video_layout as layout
        import dataset_builder.video_dataset as video

        stale = object()
        settings.load_export_settings = stale
        review.export_reviewed_dataset = stale
        layout.write_dataset_readme = stale
        video.write_standalone_exporter = stale

        cells = Path(sys.argv[1]).read_text().split("# %%\\n")[1:]
        namespace = {}
        exec(cells[0].split("# %%", 1)[0], namespace)
        assert namespace["export_reviewed_dataset"] is not stale
        assert namespace["load_export_settings"] is not stale

        def probe(path, executable):
            '''
            Verify notebook publishing without requiring actual video decoding.
            '''
            task_id = int(path.stem.split("_")[-1])
            return {
                "width": 64, "height": 32, "fps": 30,
                "frames": {6: 5, 7: 2, 8: 1}[task_id],
            }

        review._probe_video = probe
        namespace.update(
            snapshot_dir=Path(sys.argv[2]),
            object_labels=("basketball",),
            config=SimpleNamespace(
                video_dir=Path(sys.argv[3]), exports_root=Path(sys.argv[4]),
                version="0.1.1", dataset_name="basketball_video",
                rule=review.TagFilter(), ffprobe="ffprobe",
            ),
        )
        release_cell = next(
            cell for cell in cells
            if "release_dir = export_reviewed_dataset(" in cell
        )
        exec(release_cell.split("# %%", 1)[0], namespace)
        release = namespace["release_dir"]
        splits = json.loads((release / "metadata/splits.json").read_text())
        assert splits["train"] == [
            {"video_id": "project_2_task_6", "filepath": "videos/train/video_6.mp4"}
        ]
        assert not (release / "README.md").exists()
        assert "### v0.1.1" in (release.parent / "UPDATE.md").read_text()
        assert (release.parent / "export_coco_dataset.py").read_bytes() == (
            Path(video.__file__).read_bytes()
        )
        """
    )
    process = subprocess.run(
        [
            sys.executable, "-c", script, str(notebook),
            str(source), str(videos), str(exports),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert process.returncode == 0, process.stdout + process.stderr


def test_release_preserves_sparse_frames_negatives_tags_and_old_versions(
    snapshot: tuple[Path, Path, Path],
) -> None:
    """
    Export all reviewed frames with tags, original numbering, splits, and corrected boxes.
    """
    source, videos, exports = snapshot
    old = exports / "basketball_video/v0.1.0"
    old.mkdir(parents=True)
    (old / "sentinel").write_text("previous release")
    (old / "metadata").mkdir()
    write_json(old / "metadata/manifest.json", {"videos": []})
    release = export_reviewed_dataset(source, videos, exports, "0.1.1")
    assert (old / "sentinel").read_text() == "previous release"
    manifest = read_json(release / "metadata/manifest.json")
    assert len(manifest["videos"]) == 2
    assert manifest["videos"][0]["frame_mapping"]["selected_frames"] == [0, 1, 3, 4]
    assert manifest["videos"][0]["frame_mapping"]["frame_step"] is None
    assert read_json(release / "metadata/splits.json") == {
        "train": [
            {"video_id": "project_2_task_6", "filepath": "videos/train/video_6.mp4"}
        ],
        "val": [],
        "test": [
            {"video_id": "project_2_task_7", "filepath": "videos/test/video_7.mp4"}
        ],
    }
    assert set(manifest["coco_splits"]) == {"train", "val", "test"}
    assert read_json(release / "annotations/coco/instances_val.json")["images"] == []
    for video in manifest["videos"]:
        coco = read_json(release / video["annotations"]["coco"])
        assert (
            video["annotations"]["coco"]
            == f"annotations/coco/instances_{video['split']}.json"
        )
        assert video["annotations"]["cvat"].endswith("/annotations.xml")
        assert coco["categories"] == [
            {"id": 1, "name": "basketball", "supercategory": ""}
        ]
        assert coco["images"][0]["frame_index"] == 0
        assert set(coco["images"][0]) == {"id", "video_id", "frame_index", "frame_tags"}
        record = next(
            item for item in coco["videos"] if item["video_id"] == video["video_id"]
        )
        assert set(record) == {"video_id", "filepath", "width", "height"}
        assert record["filepath"] == video["video_path"].removeprefix("../")
        assert "negative" in coco["images"][0]["frame_tags"]
        assert not any(
            ann["image_id"] == coco["images"][0]["id"] for ann in coco["annotations"]
        )
        assert coco["annotations"][0]["bbox"] == [5.5, 4.0, 15.0, 21.0]
        assert coco["annotations"][0]["attributes"]["occluded"] is True
        assert coco["annotations"][0]["attributes"]["track_id"] > 0
        assert coco["annotations"][0]["attributes"]["source_track_id"] == 77
        assert coco["annotations"][0]["attributes"]["comment"] == "Corrected & saved"
        xml = ET.parse(release / video["annotations"]["cvat"]).getroot()
        assert xml.findall("track") == []
        assert "reviewed" in {
            tag.get("label") for tag in xml.find("image").findall("tag")
        }
        assert (
            xml.find("image/tag[@label='reviewed']/attribute").text
            == "Checked & approved"
        )
        assert [int(image.get("id")) for image in xml.findall("image")] == [
            image["frame_index"] for image in coco["images"]
        ]
    review = read_json(release / "metadata/reviewed_frames.json")
    assert len(review["frames"]) == 6
    assert [row["frame_index"] for row in review["frames"] if row["task_id"] == 6] == [
        0,
        1,
        3,
        4,
    ]
    copied = release.parent / "videos/train/video_6.mp4"
    (videos / "video_6.mp4").write_bytes(b"later modification")
    assert copied.read_bytes() == b"original-video-6"
    with pytest.raises(FileExistsError, match="overwrite"):
        export_reviewed_dataset(source, videos, exports, "0.1.1")


def test_filters_require_all_any_and_no_excluded_tags(
    snapshot: tuple[Path, Path, Path],
) -> None:
    """
    Keep selection explicit and retain frames independently of object presence.
    """
    source, videos, exports = snapshot
    rule = TagFilter(
        frozenset({"reviewed"}),
        frozenset({"corrected", "negative"}),
        frozenset({"needs_review"}),
    )
    summary = selection_summary(source, rule)
    assert [row["selected_frames"] for row in summary] == [2, 2, 0]
    release = export_reviewed_dataset(source, videos, exports, "0.1.1", rule=rule)
    selected = read_json(release / "metadata/manifest.json")["videos"][0]
    assert selected["frame_mapping"]["selected_frames"] == [0, 1]
    none = TagFilter(frozenset({"not_reviewed_yet"}))
    with pytest.raises(ValueError, match="No frames"):
        export_reviewed_dataset(source, videos, exports, "0.1.2", rule=none)
    assert not (exports / "basketball_video/v0.1.2").exists()


def test_split_merge_namespaces_videos_and_preserves_original_frame_indices(
    snapshot: tuple[Path, Path, Path],
) -> None:
    """
    Merge test videos without collisions in frame filenames, COCO IDs, or track IDs.
    """
    source, videos, exports = snapshot
    path = source / "task_8.xml"
    root = ET.parse(path).getroot()
    image = root.find("image")
    ET.SubElement(image, "tag", {"label": "reviewed"})
    ET.SubElement(
        image,
        "box",
        {
            "label": "basketball",
            "xtl": "1",
            "ytl": "2",
            "xbr": "11",
            "ybr": "12",
            "track_id": "77",
        },
    )
    ET.ElementTree(root).write(path, encoding="utf-8")
    data = read_json(source / "snapshot.json")
    data["tasks"][2]["xml_sha256"] = file_digest(path)
    write_json(source / "snapshot.json", data)
    release = export_reviewed_dataset(source, videos, exports, "0.1.2")
    coco = read_json(release / "annotations/coco/instances_test.json")
    assert len(coco["images"]) == 3
    assert {image["video_id"] for image in coco["images"]} == {
        "project_2_task_7",
        "project_2_task_8",
    }
    assert (
        len({(image["video_id"], image["frame_index"]) for image in coco["images"]})
        == 3
    )
    assert sum(image["frame_index"] == 0 for image in coco["images"]) == 2
    all_images, all_annotations = [], []
    for split in ("train", "val", "test"):
        data = read_json(release / f"annotations/coco/instances_{split}.json")
        all_images.extend(data["images"])
        all_annotations.extend(data["annotations"])
    assert len({image["id"] for image in all_images}) == len(all_images)
    assert len({annotation["id"] for annotation in all_annotations}) == len(
        all_annotations
    )
    assert all(
        annotation["image_id"] in {image["id"] for image in all_images}
        for annotation in all_annotations
    )
    assert (
        len(
            {annotation["attributes"]["track_id"] for annotation in coco["annotations"]}
        )
        == 2
    )
    review = read_json(release / "metadata/reviewed_frames.json")
    assert {row["coco_image_id"] for row in review["frames"]} == {
        image["id"] for image in all_images
    }


def test_dataset_names_and_categories_are_independent_of_file_layout(
    snapshot: tuple[Path, Path, Path],
) -> None:
    """
    Export a mixed-class sports dataset using the same generic split filenames.
    """
    source, videos, exports = snapshot
    path = source / "task_6.xml"
    root = ET.parse(path).getroot()
    label = ET.SubElement(root.find("meta/task/labels"), "label")
    ET.SubElement(label, "name").text = "football"
    ET.SubElement(label, "type").text = "rectangle"
    ET.SubElement(
        root.findall("image")[1],
        "box",
        {
            "label": "football",
            "xtl": "25",
            "ytl": "2",
            "xbr": "35",
            "ybr": "12",
        },
    )
    ET.ElementTree(root).write(path, encoding="utf-8")
    data = read_json(source / "snapshot.json")
    data["tasks"][0]["xml_sha256"] = file_digest(path)
    write_json(source / "snapshot.json", data)
    assert snapshot_detection_labels(source) == ("basketball", "football")
    release = export_reviewed_dataset(
        source,
        videos,
        exports,
        "0.1.2",
        dataset_name="sports_video",
        object_labels=("basketball", "football"),
    )
    assert release.name == "v0.1.2"
    assert release.parent.name == "sports_video"
    coco = read_json(release / "annotations/coco/instances_train.json")
    assert [category["name"] for category in coco["categories"]] == [
        "basketball",
        "football",
    ]
    assert {annotation["category_id"] for annotation in coco["annotations"]} == {1, 2}
    assert (
        read_json(release / "metadata/manifest.json")["dataset_name"] == "sports_video"
    )


def test_unknown_detection_labels_do_not_turn_all_frames_into_negatives(
    snapshot: tuple[Path, Path, Path],
) -> None:
    """
    Refuse misspelled classes and frame-tag labels before publishing a version.
    """
    source, videos, exports = snapshot
    for labels in [("footbal",), ("reviewed",)]:
        with pytest.raises(ValueError, match="Detection labels missing"):
            export_reviewed_dataset(
                source, videos, exports, "0.1.2", object_labels=labels
            )
    assert not (exports / "basketball_video/v0.1.2").exists()


@pytest.mark.parametrize("failure", ["changed_snapshot", "bad_box", "wrong_video"])
def test_bad_inputs_never_publish_a_partial_release(
    snapshot: tuple[Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """
    Refuse changed annotation sources, corrupt boxes, and mismatched video frames.
    """
    source, videos, exports = snapshot
    xml = source / "task_6.xml"
    if failure == "changed_snapshot":
        xml.write_text(xml.read_text() + "\n")
    elif failure == "bad_box":
        xml.write_text(xml.read_text().replace('xbr="20.5"', 'xbr="200"'))
        data = read_json(source / "snapshot.json")
        data["tasks"][0]["xml_sha256"] = file_digest(xml)
        write_json(source / "snapshot.json", data)
    else:

        def probe(path: Path, executable: str) -> dict:
            """
            Return a source frame count that cannot match CVAT.
            """
            return {"width": 64, "height": 32, "frames": 100, "fps": 30}

        monkeypatch.setattr("dataset_builder.cvat_review_export._probe_video", probe)
    with pytest.raises(ValueError):
        export_reviewed_dataset(source, videos, exports, "0.1.1")
    assert not (exports / "basketball_video/v0.1.1").exists()
    assert not [path for path in exports.rglob("*") if path.name.startswith(".")]


def test_versions_reuse_shared_media_without_recopies(
    snapshot: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Release new annotations using the existing media even after originals are moved.
    """
    source, videos, exports = snapshot
    first = export_reviewed_dataset(source, videos, exports, "0.1.1")
    manifest = read_json(first / "metadata/manifest.json")
    original_readme = (first.parent / "README.md").read_text()
    assert manifest["media_root"] == ".."
    assert manifest["layout_version"] == "2.0"
    before = {
        path: (path.stat().st_ino, path.stat().st_mtime_ns, file_digest(path))
        for path in first.parent.rglob("*.mp4")
    }
    assert len(before) == 2
    for video in manifest["videos"]:
        assert video["video_path"].startswith("../videos/")
        assert file_digest(first / video["video_path"]) == video["sha256"]
    for path in videos.glob("*.mp4"):
        path.unlink()

    def unexpected_copy(*args, **kwargs):
        """
        Fail if a later annotation release attempts to copy existing shared media.
        """
        pytest.fail("Existing shared videos must not be copied again")

    monkeypatch.setattr(
        "dataset_builder.cvat_video_layout.shutil.copy2", unexpected_copy
    )
    second = export_reviewed_dataset(source, videos, exports, "0.1.2")
    assert not (second / "videos").exists()
    assert before == {
        path: (path.stat().st_ino, path.stat().st_mtime_ns, file_digest(path))
        for path in second.parent.rglob("*.mp4")
    }
    readme = second.parent / "README.md"
    assert list(second.parent.rglob("README.md")) == [readme]
    text = readme.read_text()
    assert text == original_readme
    assert "[UPDATE.md](UPDATE.md)" in text
    assert "## What's new" not in text
    assert "Selection rule" not in text
    history = (second.parent / "UPDATE.md").read_text()
    assert history.index("### v0.1.2") < history.index("### v0.1.1")
    assert "[Splits](v0.1.2/metadata/splits.json)" in history
    assert "| Train | 4 | 5 | 80.00% |" in history
    assert "| Test | 2 | 2 | 100.00% |" in history
    assert history.count("Selection rule for all versions:") == 1


def test_later_versions_cannot_replace_shared_content(
    snapshot: tuple[Path, Path, Path],
) -> None:
    """
    Preserve media referenced by earlier versions when a later input conflicts.
    """
    source, videos, exports = snapshot
    first = export_reviewed_dataset(source, videos, exports, "0.1.1")
    shared = first.parent / "videos/train/video_6.mp4"
    checksum = file_digest(shared)
    manifest_checksum = file_digest(first / "metadata/manifest.json")
    (videos / "video_6.mp4").write_bytes(b"replacement-video")
    metadata = read_json(source / "snapshot.json")
    metadata["tasks"][0]["split"] = "test"
    write_json(source / "snapshot.json", metadata)
    with pytest.raises(ValueError, match="Shared video content changed"):
        export_reviewed_dataset(source, videos, exports, "0.1.2")
    assert file_digest(shared) == checksum
    assert file_digest(first / "metadata/manifest.json") == manifest_checksum
    assert not (first.parent / "v0.1.2").exists()


@pytest.mark.parametrize(("task_id", "new_split"), [(6, "test"), (7, "train")])
def test_split_changes_reuse_media_and_preserve_earlier_versions(
    snapshot: tuple[Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    task_id: int,
    new_split: str,
) -> None:
    """
    Change version membership without copying media or modifying a prior release.
    """
    source, videos, exports = snapshot
    first = export_reviewed_dataset(source, videos, exports, "0.1.1")
    old_files = {path: file_digest(path) for path in first.rglob("*") if path.is_file()}
    media = {
        path: (path.stat().st_ino, file_digest(path))
        for path in first.parent.rglob("*.mp4")
    }
    old_video = next(
        video
        for video in read_json(first / "metadata/manifest.json")["videos"]
        if video["cvat_task_id"] == task_id
    )
    metadata = read_json(source / "snapshot.json")
    task = next(task for task in metadata["tasks"] if task["task_id"] == task_id)
    task["split"] = new_split
    write_json(source / "snapshot.json", metadata)
    (videos / task["filename"]).unlink()

    def unexpected_copy(*args, **kwargs):
        """
        Fail if changed split membership creates another video copy.
        """
        pytest.fail("Split changes must reuse the stored media path")

    monkeypatch.setattr(
        "dataset_builder.cvat_video_layout.shutil.copy2", unexpected_copy
    )
    second = export_reviewed_dataset(source, videos, exports, "0.1.2")
    new_video = next(
        video
        for video in read_json(second / "metadata/manifest.json")["videos"]
        if video["cvat_task_id"] == task_id
    )
    assert new_video["video_path"] == old_video["video_path"]
    assert new_video["split"] == new_split != old_video["split"]
    assert new_video["annotations"]["coco"].endswith(f"instances_{new_split}.json")
    assert f"/{new_split}/" in new_video["annotations"]["cvat"]
    splits = read_json(second / "metadata/splits.json")
    membership = {
        "video_id": new_video["video_id"],
        "filepath": old_video["video_path"].removeprefix("../"),
    }
    assert membership in splits[new_split]
    assert membership not in splits[old_video["split"]]
    assert (second.parent / membership["filepath"]).is_file()
    coco = read_json(second / new_video["annotations"]["coco"])
    assert any(image["video_id"] == new_video["video_id"] for image in coco["images"])
    assert old_files == {path: file_digest(path) for path in old_files}
    assert media == {
        path: (path.stat().st_ino, file_digest(path))
        for path in first.parent.rglob("*.mp4")
    }


def test_failed_later_release_removes_only_its_new_shared_media(
    snapshot: tuple[Path, Path, Path],
) -> None:
    """
    Roll back new media without disturbing videos already used by a published version.
    """
    source, videos, exports = snapshot
    first = export_reviewed_dataset(source, videos, exports, "0.1.1")
    existing = {path: file_digest(path) for path in first.parent.rglob("*.mp4")}
    path = source / "task_8.xml"
    root = ET.parse(path).getroot()
    image = root.find("image")
    ET.SubElement(image, "tag", {"label": "reviewed"})
    ET.SubElement(
        image,
        "box",
        {"label": "basketball", "xtl": "0", "ytl": "0", "xbr": "500", "ybr": "5"},
    )
    ET.ElementTree(root).write(path, encoding="utf-8")
    metadata = read_json(source / "snapshot.json")
    metadata["tasks"][2]["xml_sha256"] = file_digest(path)
    write_json(source / "snapshot.json", metadata)
    with pytest.raises(ValueError, match="Invalid bounding box"):
        export_reviewed_dataset(source, videos, exports, "0.1.2")
    assert existing == {path: file_digest(path) for path in first.parent.rglob("*.mp4")}
    assert not (first.parent / "v0.1.2").exists()


def test_login_preserves_special_characters_and_hides_secrets(tmp_path: Path) -> None:
    """
    Parse literal INI secrets without leaking values through repr or parse errors.
    """
    path = tmp_path / ".cvat_login"
    path.write_text(
        "[cvat]\nurl=http://localhost:8080\nusername=test-user\npassword=private%token\n"
    )
    login = read_login(path)
    assert login.password == "private%token"
    assert "private%token" not in repr(login)
    assert "test-user" not in repr(login)
    path.write_text("[cvat]\nprivate%token is malformed\n")
    with pytest.raises(ValueError) as error:
        read_login(path)
    assert "private%token" not in str(error.value)


def test_client_authenticates_without_annotation_mutations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify login payload isolation and reject any attempted annotation POST.
    """
    from io import BytesIO

    requests = []

    def open_request(request, timeout):
        """
        Supply a synthetic login result without calling a real CVAT service.
        """
        requests.append(request)
        return BytesIO(json.dumps({"key": "test-token"}).encode())

    monkeypatch.setattr("urllib.request.urlopen", open_request)
    client = CvatExportClient(CvatLogin("http://localhost:8080", "test", "test"))
    assert len(requests) == 1
    assert requests[0].full_url.endswith("/auth/login")
    with pytest.raises(ValueError, match="Only login and export"):
        client._json("/tasks/8/annotations", {})
    assert len(requests) == 1


@pytest.fixture
def project_client(monkeypatch: pytest.MonkeyPatch) -> tuple:
    """
    Provide two paginated CVAT task pages belonging to a different project.
    """
    from urllib.parse import parse_qs, urlsplit

    tasks = {
        task_id: {
            "id": task_id,
            "project_id": 23,
            "mode": "interpolation",
            "subset": subset,
            "name": f"Sports clip {task_id}",
            "updated_date": "2026-12-03T00:00:00Z",
        }
        for task_id, subset in [(101, "Train"), (102, "Validation"), (103, "Test")]
    }
    metas = {
        task_id: {
            "frames": [{"name": f"clip_{task_id}.mp4", "width": 64, "height": 32}],
            "size": 5,
            "start_frame": 0,
            "stop_frame": 4,
            "frame_filter": "",
            "deleted_frames": [],
        }
        for task_id in tasks
    }
    requests = []

    def request(client, endpoint, body=None):
        """
        Serve only metadata and authentication; reject unplanned endpoints.
        """
        requests.append(endpoint)
        if endpoint == "/auth/login":
            return {"key": "test-token"}
        assert body is None
        if endpoint == "/projects/23":
            return {"id": 23, "name": "Mixed sports"}
        if endpoint == "/server/about":
            return {"version": "test-version"}
        url = urlsplit(endpoint)
        if url.path == "/tasks":
            query = parse_qs(url.query)
            assert query["project_id"] == ["23"]
            if query["page"] == ["1"]:
                return {"results": [tasks[102]], "next": "page-2"}
            assert query["page"] == ["2"]
            return {"results": [tasks[103], tasks[101]], "next": None}
        for task_id, task in tasks.items():
            if endpoint == f"/tasks/{task_id}":
                return task.copy()
            if endpoint == f"/tasks/{task_id}/data/meta":
                return metas[task_id]
        raise AssertionError(endpoint)

    monkeypatch.setattr(CvatExportClient, "_json", request)
    client = CvatExportClient(CvatLogin("http://localhost:8080", "test", "test"))
    return client, tasks, metas, requests


def test_project_discovery_uses_all_pages_and_neutral_stable_ids(
    project_client: tuple,
) -> None:
    """
    Discover all splits for any project without borrowing Project 2's task registry.
    """
    client, _, _, requests = project_client
    sources = client.discover_sources(23)
    assert sources == (
        TaskSource(101, "project_23_task_101", "clip_101.mp4", "train"),
        TaskSource(102, "project_23_task_102", "clip_102.mp4", "val"),
        TaskSource(103, "project_23_task_103", "clip_103.mp4", "test"),
    )
    assert sum(endpoint.startswith("/tasks?") for endpoint in requests) == 2
    selected = client.discover_sources(23, task_ids=(103,))
    assert selected == (sources[2],)
    assert not any("annotations" in endpoint for endpoint in requests)


def test_discovery_rejects_foreign_or_invalid_task_selection(
    project_client: tuple,
) -> None:
    """
    Prevent task selection from borrowing sources from another project.
    """
    client, _, _, _ = project_client
    sources = client.discover_sources(23, task_ids=(102,))
    assert sources[0].video_id == "project_23_task_102"
    with pytest.raises(ValueError, match="missing from project 23"):
        client.discover_sources(23, task_ids=(6,))
    with pytest.raises(ValueError, match="positive CVAT project ID"):
        client.discover_sources(0)
    with pytest.raises(ValueError, match="distinct positive task IDs"):
        client.discover_sources(23, task_ids=())


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("foreign_project", "another project"),
        ("image_task", "one video"),
        ("unknown_subset", "subset in CVAT"),
        ("sampled_video", "unsampled video"),
    ],
)
def test_discovery_rejects_sources_without_a_reliable_video_split(
    project_client: tuple, failure: str, message: str
) -> None:
    """
    Refuse mixed projects, image tasks, missing splits, and sampled source frames.
    """
    client, tasks, metas, _ = project_client
    if failure == "foreign_project":
        tasks[101]["project_id"] = 2
    elif failure == "image_task":
        tasks[101]["mode"] = "annotation"
    elif failure == "unknown_subset":
        tasks[101]["subset"] = "default"
    else:
        metas[101]["frame_filter"] = "step=2"
    with pytest.raises(ValueError, match=message):
        client.discover_sources(23)


def test_snapshot_download_records_the_selected_project_and_sources(
    project_client: tuple, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Save another project's discovered identities and prevent stale split exports.
    """
    client, tasks, _, _ = project_client

    def download(client, task_id, destination, timeout):
        """
        Stand in for a native XML export without contacting CVAT.
        """
        destination.write_text("<annotations/>")

    monkeypatch.setattr(CvatExportClient, "_download_xml", download)
    sources = client.discover_sources(23, task_ids=(102,))
    directory = client.download_snapshot(tmp_path, sources, project_id=23)
    assert snapshot_sources(directory, project_id=23, task_ids=(102,)) == sources
    assert read_json(directory / "snapshot.json")["project_id"] == 23
    tasks[102]["subset"] = "Test"
    with pytest.raises(ValueError, match="video or split changed"):
        client.download_snapshot(tmp_path, sources, project_id=23)


def test_snapshot_reuse_checks_project_and_task_selection(
    snapshot: tuple[Path, Path, Path],
) -> None:
    """
    Block accidental reuse of another project's annotations or a different task set.
    """
    directory, _, _ = snapshot
    sources = snapshot_sources(directory, project_id=2)
    assert [source.task_id for source in sources] == [6, 7, 8]
    assert snapshot_sources(directory, project_id=2, task_ids=(8, 7, 6)) == sources
    with pytest.raises(ValueError, match="selected project 23"):
        snapshot_sources(directory, project_id=23)
    with pytest.raises(ValueError, match="Snapshot tasks differ"):
        snapshot_sources(directory, project_id=2, task_ids=(6, 7))
    assert snapshot_detection_labels(directory) == ("basketball",)


def test_cached_source_names_cannot_change_exported_project_task_ids(
    snapshot: tuple[Path, Path, Path],
) -> None:
    """
    Use one identity format across cached snapshots, COCO, XML paths, and metadata.
    """
    source, videos, exports = snapshot
    path = source / "snapshot.json"
    data = read_json(path)
    for task in data["tasks"]:
        task["video_id"] = f"arbitrary_name_{task['task_id']}"
    write_json(path, data)
    before = file_digest(path)
    assert [source.video_id for source in snapshot_sources(source, project_id=2)] == [
        "project_2_task_6",
        "project_2_task_7",
        "project_2_task_8",
    ]
    release = export_reviewed_dataset(source, videos, exports, "0.0.1")
    manifest = read_json(release / "metadata/manifest.json")
    review = read_json(release / "metadata/reviewed_frames.json")
    for video in manifest["videos"]:
        identity = f"project_2_task_{video['cvat_task_id']}"
        assert video["video_id"] == identity
        assert f"/{identity}/annotations.xml" in video["annotations"]["cvat"]
        coco = read_json(release / video["annotations"]["coco"])
        assert all(image["video_id"] == identity for image in coco["images"])
        assert {video["video_id"] for video in coco["videos"]} == {identity}
        assert all(
            frame["video_id"] == identity
            for frame in review["frames"]
            if frame["task_id"] == video["cvat_task_id"]
        )
    assert file_digest(path) == before
