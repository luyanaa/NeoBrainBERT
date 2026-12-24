"""Deterministic tests for remote L2 verification and local keep-latest-one retention."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from scripts.verify_l2_remote import (
    L2VerifyError,
    RemoteDriftError,
    verify_l2_remote,
)

REPO_ID = "luyanaa/NeoBrainBERT"
PIN_ID = "pin_abc"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _rewrite_sums(root: Path) -> None:
    lines = []
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.name != "SHA256SUMS"):
        rel = path.relative_to(root).as_posix()
        lines.append(f"{_sha(path.read_bytes())}  {rel}")
    (root / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_bundle(
    parent: Path,
    label: str,
    *,
    step: int = 10,
    token: int | None = None,
    pin_id: str | None = PIN_ID,
) -> Path:
    root = parent / label
    root.mkdir(parents=True)
    files: dict[str, bytes] = {
        "checkpoint/COMMITTED": b"committed\n",
        "checkpoint/manifest.json": b'{"files": []}\n',
        "checkpoint/trainer_state.json": json.dumps(
            {"step": step}, sort_keys=True
        ).encode("utf-8"),
        "cache/cache_state.db": b"SQLite format 3\x00" + b"\x00" * 256,
        "cache/producer_status.json": b'{"state": "idle"}\n',
    }
    store_files: list[str] = []
    if pin_id is not None:
        files[f"cache/snapshots/{pin_id}/build_meta.json"] = json.dumps(
            {"shard_index_file": "shard_index.jsonl"}, sort_keys=True
        ).encode("utf-8")
        store_files = ["shards/t0.man", "shards/v0.man"]
        files["cache/store/shards/t0.man"] = b'{"split": "train"}\n'
        files["cache/store/shards/v0.man"] = b'{"split": "val"}\n'
    manifest = {
        "label": label,
        "checkpoint_name": f"checkpoint_{step:08d}",
        "step": step,
        "snapshot_pin_id": pin_id,
        "store_files": store_files,
        "created_utc": "2026-01-01T00:00:00Z",
    }
    if token is not None:
        manifest["tokens"] = token
    files["archive_manifest.json"] = json.dumps(
        manifest, sort_keys=True, indent=2
    ).encode("utf-8")
    for rel, data in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    _rewrite_sums(root)
    return root


def _remote_files(
    root: Path,
    *,
    marker_mutator=None,
) -> dict[str, bytes]:
    remote = {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }
    sums = remote["SHA256SUMS"]
    marker = {
        "archive": root.name,
        "sha256sums_sha256": _sha(sums),
        "committed_utc": "2026-01-02T00:00:00Z",
    }
    if marker_mutator is not None:
        marker = marker_mutator(marker)
    remote["ARCHIVE_COMMITTED.json"] = json.dumps(marker, sort_keys=True).encode("utf-8")
    return remote


class FakeApi:
    def __init__(
        self,
        prefix: str,
        remote_files: dict[str, bytes],
        *,
        revision: str = "a" * 40,
        include_sha256: bool = False,
        include_dirs: bool = True,
        pin_mode: str = "sha",
    ) -> None:
        self.prefix = prefix
        self.remote_files = remote_files
        self.revision = revision
        self.include_sha256 = include_sha256
        self.include_dirs = include_dirs
        self.pin_mode = pin_mode
        self.list_calls = 0
        self.list_revisions: list[str | None] = []
        self.before_second_list = None

    def get_valid_revision_detail(self, model_id: str):
        if self.pin_mode == "none":
            raise RuntimeError("no revision detail")
        if self.pin_mode == "no_sha":
            return {"Revision": "master"}
        return {"Revision": "master", "Sha": self.revision}

    def get_model_branches_and_tags_details(self, model_id: str):
        if self.pin_mode == "none":
            return [], []
        if self.pin_mode == "no_sha":
            return [{"Revision": "master"}], []
        return [{"Revision": "master", "Sha": self.revision}], []

    def get_model_files(
        self,
        model_id: str,
        revision: str | None = None,
        root: str | None = None,
        recursive: bool = True,
    ):
        self.list_calls += 1
        self.list_revisions.append(revision)
        if self.list_calls == 2 and self.before_second_list is not None:
            self.before_second_list()
        entries = []
        if self.include_dirs:
            directories = {""}
            for rel in self.remote_files:
                parts = rel.split("/")[:-1]
                for idx in range(1, len(parts) + 1):
                    directories.add("/".join(parts[:idx]))
            for directory in sorted(directories):
                path = self.prefix if not directory else f"{self.prefix}/{directory}"
                entries.append({"Path": path, "Size": 0})
        for rel, data in sorted(self.remote_files.items()):
            entry = {"Path": f"{self.prefix}/{rel}", "Size": len(data)}
            if self.include_sha256:
                entry["Sha256"] = _sha(data)
            entries.append(entry)
        return entries


class FakeDownloader:
    def __init__(
        self,
        prefix: str,
        remote_files: dict[str, bytes],
        *,
        corrupt: dict[str, bytes] | None = None,
    ) -> None:
        self.prefix = prefix
        self.remote_files = remote_files
        self.corrupt = dict(corrupt or {})
        self.calls: list[tuple[str, str | None]] = []

    def __call__(
        self,
        repo_id: str,
        file_path: str,
        revision: str | None,
        dest_dir: Path,
    ) -> Path:
        self.calls.append((file_path, revision))
        assert file_path.startswith(self.prefix + "/")
        rel = file_path[len(self.prefix) + 1 :]
        if rel not in self.remote_files:
            raise FileNotFoundError(file_path)
        data = self.corrupt.get(rel, self.remote_files[rel])
        target = Path(dest_dir) / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return target


def _verify_archive_for_setup(root: Path, parent: Path) -> None:
    prefix = f"l2/{root.name}"
    remote = _remote_files(root)
    api = FakeApi(prefix, remote, include_sha256=True)
    downloader = FakeDownloader(prefix, remote)
    verify_l2_remote(
        root,
        repo_id=REPO_ID,
        path_in_repo=prefix,
        retention_parent=parent,
        keep_local1=False,
        prune=False,
        api=api,
        downloader=downloader,
    )


def test_verify_success_receipt_and_db_list_sha_skip(tmp_path: Path):
    parent = tmp_path / "l2_29m"
    parent.mkdir()
    label = "T29_000010M"
    prefix = f"l2/{label}"
    root = _write_bundle(parent, label, step=10)
    remote = _remote_files(root)
    revision = "1" * 40
    api = FakeApi(prefix, remote, revision=revision, include_sha256=True)
    downloader = FakeDownloader(prefix, remote)

    result = verify_l2_remote(
        root,
        repo_id=REPO_ID,
        path_in_repo=prefix,
        retention_parent=parent,
        keep_local1=True,
        prune=False,
        api=api,
        downloader=downloader,
    )

    assert result["ok"] is True
    proof = result["proof"]
    assert proof["remote_revision"] == revision
    assert proof["revision_pinned"] is True
    assert proof["remote_ref"] is None
    assert proof["tree_fingerprint_before"] == proof["tree_fingerprint_after"]
    assert proof["sha256sums_sha256"] == _sha((root / "SHA256SUMS").read_bytes())
    assert proof["archive_manifest_sha256"] == _sha(
        (root / "archive_manifest.json").read_bytes()
    )
    assert proof["manifest_step"] == 10
    assert proof["verified_utc8"].endswith("+08:00")

    receipt = parent / ".verified" / f"{label}.json"
    assert receipt.is_file()
    assert json.loads(receipt.read_text(encoding="utf-8")) == proof
    assert not (root / ".verified").exists()
    assert result["retention"]["dry_run"] is True
    assert result["retention"]["deleted"] == []

    downloaded_rels = {fp[len(prefix) + 1 :] for fp, _ in downloader.calls}
    assert "cache/cache_state.db" not in downloaded_rels
    assert {
        "ARCHIVE_COMMITTED.json",
        "SHA256SUMS",
        "archive_manifest.json",
        "checkpoint/COMMITTED",
        "checkpoint/trainer_state.json",
        f"cache/snapshots/{PIN_ID}/build_meta.json",
        "cache/store/shards/t0.man",
        "cache/store/shards/v0.man",
    } <= downloaded_rels
    assert {rev for _, rev in downloader.calls} == {revision}

    spot = {item["path"]: item for item in proof["spotchecked_files"]}
    assert spot["cache/cache_state.db"]["verified_via"] == "remote_list_sha256"
    assert spot["checkpoint/trainer_state.json"]["verified_via"] == "download"
    assert api.list_revisions == [revision]


def test_marker_mismatch_fails_without_receipt_or_pruning(tmp_path: Path):
    parent = tmp_path / "l2_29m"
    parent.mkdir()
    old_label = "T29_000005M"
    old_root = _write_bundle(parent, old_label, step=5)
    _verify_archive_for_setup(old_root, parent)

    label = "T29_000010M"
    prefix = f"l2/{label}"
    root = _write_bundle(parent, label, step=10)
    remote = _remote_files(
        root, marker_mutator=lambda marker: {**marker, "sha256sums_sha256": "0" * 64}
    )
    api = FakeApi(prefix, remote)
    downloader = FakeDownloader(prefix, remote)

    with pytest.raises(L2VerifyError, match="sha256sums"):
        verify_l2_remote(
            root,
            repo_id=REPO_ID,
            path_in_repo=prefix,
            retention_parent=parent,
            keep_local1=True,
            prune=True,
            api=api,
            downloader=downloader,
        )

    assert root.is_dir()
    assert old_root.is_dir()
    assert (parent / ".verified" / f"{old_label}.json").is_file()
    assert not (parent / ".verified" / f"{label}.json").exists()


def test_bad_selected_content_fails_before_receipt_or_prune(tmp_path: Path):
    parent = tmp_path / "l2_29m"
    parent.mkdir()
    old_label = "T29_000005M"
    old_root = _write_bundle(parent, old_label, step=5)
    _verify_archive_for_setup(old_root, parent)

    label = "T29_000010M"
    prefix = f"l2/{label}"
    root = _write_bundle(parent, label, step=10)
    remote = _remote_files(root)
    api = FakeApi(prefix, remote)
    downloader = FakeDownloader(
        prefix,
        remote,
        corrupt={"checkpoint/trainer_state.json": b'{"step": 999}\n'},
    )

    with pytest.raises(L2VerifyError, match="SHA-256 mismatch"):
        verify_l2_remote(
            root,
            repo_id=REPO_ID,
            path_in_repo=prefix,
            retention_parent=parent,
            keep_local1=True,
            prune=True,
            api=api,
            downloader=downloader,
        )

    assert root.is_dir()
    assert old_root.is_dir()
    assert not (parent / ".verified" / f"{label}.json").exists()


def test_unverified_modified_test_and_symlink_retained_verified_older_pruned(
    tmp_path: Path,
):
    parent = tmp_path / "l2_29m"
    parent.mkdir()

    older_label = "T29_000020M"
    older_root = _write_bundle(parent, older_label, step=20)
    _verify_archive_for_setup(older_root, parent)

    unverified_label = "T29_000025M"
    unverified_root = _write_bundle(parent, unverified_label, step=25)

    modified_label = "T29_000015M"
    modified_root = _write_bundle(parent, modified_label, step=15)
    _verify_archive_for_setup(modified_root, parent)
    (modified_root / "SHA256SUMS").write_bytes(
        (modified_root / "SHA256SUMS").read_bytes() + b"\n"
    )

    test_label = "T29_000035M_verify_test"
    test_root = _write_bundle(parent, test_label, step=35)
    _verify_archive_for_setup(test_root, parent)

    outside_label = "T29_000099M"
    outside_target = _write_bundle(tmp_path, outside_label, step=99)
    _verify_archive_for_setup(outside_target, parent)
    symlink_path = parent / outside_label
    symlink_path.symlink_to(outside_target, target_is_directory=True)

    notes = parent / "notes"
    notes.mkdir()
    (notes / "keep.txt").write_text("do not delete", encoding="utf-8")

    current_label = "T29_000030M"
    prefix = f"l2/{current_label}"
    current_root = _write_bundle(parent, current_label, step=30)
    # Make the older verified directory look newer by timestamp; step must win.
    os.utime(current_root, (1_000_000, 1_000_000))
    os.utime(older_root, (2_000_000, 2_000_000))

    remote = _remote_files(current_root)
    api = FakeApi(prefix, remote, include_sha256=True)
    downloader = FakeDownloader(prefix, remote)

    dry = verify_l2_remote(
        current_root,
        repo_id=REPO_ID,
        path_in_repo=prefix,
        retention_parent=parent,
        keep_local1=True,
        prune=False,
        api=api,
        downloader=downloader,
    )
    assert dry["retention"]["dry_run"] is True
    assert dry["retention"]["deleted"] == []
    assert older_label in dry["retention"]["delete"]
    assert older_root.is_dir()

    api2 = FakeApi(prefix, remote, include_sha256=True)
    downloader2 = FakeDownloader(prefix, remote)
    result = verify_l2_remote(
        current_root,
        repo_id=REPO_ID,
        path_in_repo=prefix,
        retention_parent=parent,
        keep_local1=True,
        prune=True,
        api=api2,
        downloader=downloader2,
    )

    assert result["retention"]["deleted"] == [older_label]
    assert current_label in result["retention"]["keep"]
    assert not older_root.exists()
    assert current_root.is_dir()
    assert unverified_root.is_dir()
    assert modified_root.is_dir()
    assert test_root.is_dir()
    assert symlink_path.is_symlink()
    assert outside_target.is_dir()
    assert (outside_target / "archive_manifest.json").is_file()
    assert notes.is_dir() and (notes / "keep.txt").is_file()
    assert unverified_label in result["retention"]["retained_unverified"]
    assert modified_label in result["retention"]["retained_unverified"]
    assert test_label in result["retention"]["skipped_test_dirs"]
    assert outside_label in result["retention"]["skipped_symlinks"]
    assert (parent / ".verified" / f"{current_label}.json").is_file()


def test_current_candidate_never_deleted_when_not_latest_and_db_downloaded(
    tmp_path: Path,
):
    parent = tmp_path / "l2_29m"
    parent.mkdir()

    oldest_label = "T29_000005M"
    oldest_root = _write_bundle(parent, oldest_label, step=5)
    _verify_archive_for_setup(oldest_root, parent)

    latest_label = "T29_000020M"
    latest_root = _write_bundle(parent, latest_label, step=20)
    _verify_archive_for_setup(latest_root, parent)

    current_label = "T29_000010M"
    prefix = f"l2/{current_label}"
    current_root = _write_bundle(parent, current_label, step=10)
    remote = _remote_files(current_root)
    api = FakeApi(prefix, remote, include_sha256=False)
    downloader = FakeDownloader(prefix, remote)

    result = verify_l2_remote(
        current_root,
        repo_id=REPO_ID,
        path_in_repo=prefix,
        retention_parent=parent,
        keep_local1=True,
        prune=True,
        api=api,
        downloader=downloader,
    )

    assert result["retention"]["deleted"] == [oldest_label]
    assert not oldest_root.exists()
    assert latest_root.is_dir()
    assert current_root.is_dir()  # current candidate is protected even though older
    assert set(result["retention"]["keep"]) == {latest_label, current_label}
    downloaded_rels = {fp[len(prefix) + 1 :] for fp, _ in downloader.calls}
    assert "cache/cache_state.db" in downloaded_rels
    spot = {item["path"]: item for item in result["proof"]["spotchecked_files"]}
    assert spot["cache/cache_state.db"]["verified_via"] == "download"


def test_path_traversal_manifest_and_remote_path_rejected(tmp_path: Path):
    parent = tmp_path / "l2_29m"
    parent.mkdir()
    label = "T29_000010M"
    prefix = f"l2/{label}"
    root = _write_bundle(parent, label, step=10)
    manifest = json.loads((root / "archive_manifest.json").read_text(encoding="utf-8"))
    manifest["snapshot_pin_id"] = "../../escape"
    (root / "archive_manifest.json").write_text(
        json.dumps(manifest, sort_keys=True, indent=2), encoding="utf-8"
    )
    _rewrite_sums(root)
    remote = _remote_files(root)
    api = FakeApi(prefix, remote)
    downloader = FakeDownloader(prefix, remote)

    with pytest.raises(L2VerifyError, match="snapshot_pin_id"):
        verify_l2_remote(
            root,
            repo_id=REPO_ID,
            path_in_repo=prefix,
            retention_parent=parent,
            keep_local1=True,
            prune=True,
            api=api,
            downloader=downloader,
        )
    assert api.list_calls == 0
    assert downloader.calls == []
    assert not (parent / ".verified" / f"{label}.json").exists()
    assert not (tmp_path / "escape").exists()

    bad_label = "T29_000011M"
    bad_prefix = f"l2/{bad_label}"
    bad_root = _write_bundle(parent, bad_label, step=11)
    bad_remote = _remote_files(bad_root)
    bad_remote["../escape.txt"] = b"outside"
    bad_api = FakeApi(bad_prefix, bad_remote, include_dirs=False)
    bad_downloader = FakeDownloader(bad_prefix, bad_remote)

    with pytest.raises(L2VerifyError, match="unsafe remote path"):
        verify_l2_remote(
            bad_root,
            repo_id=REPO_ID,
            path_in_repo=bad_prefix,
            retention_parent=parent,
            keep_local1=False,
            prune=False,
            api=bad_api,
            downloader=bad_downloader,
        )
    assert bad_downloader.calls == []
    assert not (parent / ".verified" / f"{bad_label}.json").exists()
    assert not (tmp_path / "escape.txt").exists()


def test_unpinned_fallback_uses_double_tree_fingerprint_and_detects_drift(
    tmp_path: Path,
):
    parent = tmp_path / "l2_29m"
    parent.mkdir()
    label = "T29_000010M"
    prefix = f"l2/{label}"
    root = _write_bundle(parent, label, step=10)
    remote = _remote_files(root)
    api = FakeApi(prefix, remote, pin_mode="no_sha", include_sha256=True)
    downloader = FakeDownloader(prefix, remote)

    result = verify_l2_remote(
        root,
        repo_id=REPO_ID,
        path_in_repo=prefix,
        retention_parent=parent,
        keep_local1=False,
        prune=False,
        api=api,
        downloader=downloader,
    )
    proof = result["proof"]
    assert proof["revision_pinned"] is False
    assert proof["remote_revision"] is None
    assert proof["remote_ref"] == "master"
    assert proof["tree_fingerprint_before"] == proof["tree_fingerprint_after"]
    assert api.list_calls == 2
    assert {rev for _, rev in downloader.calls} == {"master"}

    drift_label = "T29_000011M"
    drift_prefix = f"l2/{drift_label}"
    drift_root = _write_bundle(parent, drift_label, step=11)
    drift_remote = _remote_files(drift_root)
    drift_api = FakeApi(drift_prefix, drift_remote, pin_mode="no_sha")
    drift_api.before_second_list = lambda: drift_remote.__setitem__(
        "cache/store/shards/extra.txt", b"unexpected"
    )
    drift_downloader = FakeDownloader(drift_prefix, drift_remote)

    with pytest.raises(RemoteDriftError, match="changed"):
        verify_l2_remote(
            drift_root,
            repo_id=REPO_ID,
            path_in_repo=drift_prefix,
            retention_parent=parent,
            keep_local1=True,
            prune=True,
            api=drift_api,
            downloader=drift_downloader,
        )
    assert drift_root.is_dir()
    assert not (parent / ".verified" / f"{drift_label}.json").exists()
