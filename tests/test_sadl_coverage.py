"""Coverage/offline behavior of the S1 EEGMMIDB loaders."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import mne
import numpy as np
import pytest
import torch


def _load_script(name: str, filename: str):
    path = Path(__file__).resolve().parents[1] / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _ablation():
    return _load_script("sadl_coverage_ablation", "run_eegmmidb_ablation.py")


def _coverage():
    return _load_script("sadl_coverage_helper", "sadl_coverage.py")


class FakeRaw:
    def __init__(
        self,
        *,
        sfreq: float = 160.0,
        mi_codes=None,
        data: np.ndarray | None = None,
        ch_names=("C3", "C4"),
    ):
        self.info = {"sfreq": float(sfreq)}
        self.ch_names = list(ch_names)
        self.mi_codes = [] if mi_codes is None else list(mi_codes)
        if data is None:
            data = np.zeros((len(self.ch_names), 160 * 8), dtype=np.float32)
        self._data = np.asarray(data, dtype=np.float32)

    def get_data(self):
        return self._data


class FakeEpochs:
    def __init__(self, raw, events, event_id=None, **kwargs):
        self.raw = raw
        self.events = events
        self.event_id = event_id

    def get_data(self):
        return np.zeros(
            (len(self.events), len(self.raw.ch_names), 640), dtype=np.float32
        )


def _fake_events_from_annotations(raw, event_id=None, verbose=False):
    events = np.asarray(
        [[idx * 10, 0, int(code)] for idx, code in enumerate(raw.mi_codes)],
        dtype=np.int64,
    ).reshape(-1, 3)
    return events, dict(event_id or {"T1": 0, "T2": 1})


def _install_decoder(monkeypatch, ablation, read_fn):
    monkeypatch.setattr(ablation, "_read_and_standardize_raw", read_fn)
    monkeypatch.setattr(
        ablation,
        "_extract_coords_from_raw",
        lambda raw: np.zeros((len(raw.ch_names), 3), dtype=np.float32),
    )
    monkeypatch.setattr(
        ablation,
        "_epoch_tokens",
        lambda *args, **kwargs: (
            torch.zeros(1, 1, 4),
            torch.zeros(1, 1, 4),
        ),
    )
    monkeypatch.setattr(
        mne, "events_from_annotations", _fake_events_from_annotations
    )
    monkeypatch.setattr(mne, "Epochs", FakeEpochs)


def _make_files(raw_dir, ablation, subjects, runs, content=b"not-a-real-edf"):
    for subject in subjects:
        for run in runs:
            path = ablation._eegbci_run_path(raw_dir, subject, run)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)


def _forbid_downloads(monkeypatch, ablation):
    def _fail(*args, **kwargs):
        raise AssertionError("download attempted in offline mode")

    monkeypatch.setattr(ablation, "_load_eegbci_files", _fail)
    monkeypatch.setattr(ablation, "_download_subjects_parallel", _fail)


def test_offline_missing_files_never_downloads_and_reports_requested(tmp_path, monkeypatch):
    ablation = _ablation()
    coverage = _coverage()
    raw_dir = tmp_path / "raw"
    _forbid_downloads(monkeypatch, ablation)

    # A .part download and a stray tmp file are not requested EDFs.
    s001 = raw_dir / "MNE-eegbci-data/files/eegmmidb/1.0.0/S001"
    s001.mkdir(parents=True)
    (s001 / "S001R04.edf.part").write_bytes(b"partial-download")
    (s001 / "tmp-abandoned").write_bytes(b"tmp")

    mi, rest, report = coverage.load_datasets(
        ablation,
        [1, 2],
        raw_dir,
        [4, 8, 12],
        [2, 1],
        offline=True,
    )

    assert mi is None
    assert rest is None
    assert report["complete"] is False
    assert report["offline"] is True
    assert report["expected_subjects"] == [1, 2]
    assert report["runs"] == {"mi": [4, 8, 12], "rest": [2, 1]}
    assert len(report["requested_files"]) == 10
    assert len(report["requested_files_by_task"]["mi"]) == 6
    assert len(report["requested_files_by_task"]["rest"]) == 4
    assert len(report["missing_files"]) == 10
    assert not any(path.endswith(".part") for path in report["requested_files"])
    assert "S001R04.edf.part" not in json.dumps(report["requested_files"])
    assert report["failures"] == []
    assert report["subject_set_check"]["ok"] is False
    assert report["subject_set_check"]["mi_missing"] == [1, 2]
    assert report["subject_set_check"]["rest_missing"] == [1, 2]
    for subject in ("1", "2"):
        assert set(report["subjects"][subject]["mi"]["runs"]) == {"4", "8", "12"}
        assert set(report["subjects"][subject]["rest"]["runs"]) == {"1", "2"}
        assert report["subjects"][subject]["mi"]["both_classes"] is False
        assert report["subjects"][subject]["rest"]["complete"] is False
    json.dumps(report)


def test_offline_decodes_actual_labels_and_counts_and_is_complete(tmp_path, monkeypatch):
    ablation = _ablation()
    coverage = _coverage()
    raw_dir = tmp_path / "raw"
    _forbid_downloads(monkeypatch, ablation)
    _make_files(raw_dir, ablation, [1, 2], [1, 2, 4, 8, 12])

    rest2 = np.zeros((2, 160 * 12), dtype=np.float32)  # 3 epochs at 4 s/160 Hz
    rest1 = np.zeros((2, 160 * 8), dtype=np.float32)  # 2 epochs

    def fake_read(edf_path):
        name = Path(edf_path).name
        if name.endswith("R04.edf"):
            return FakeRaw(mi_codes=[0, 0, 0, 1])
        if name.endswith("R08.edf"):
            return FakeRaw(mi_codes=[1, 1])
        if name.endswith("R12.edf"):
            return FakeRaw(mi_codes=[0, 1, 1])
        if name.endswith("R01.edf"):
            return FakeRaw(data=rest1)
        if name.endswith("R02.edf"):
            return FakeRaw(data=rest2)
        raise AssertionError(name)

    _install_decoder(monkeypatch, ablation, fake_read)
    mi, rest, report = coverage.load_datasets(
        ablation, [2, 1], raw_dir, [4, 8, 12], [1, 2], offline=True
    )

    assert report["complete"] is True
    assert report["missing_files"] == []
    assert report["failures"] == []
    assert report["subject_set_check"]["ok"] is True
    assert report["subject_set_check"]["mi_loaded"] == [1, 2]
    assert report["subject_set_check"]["rest_loaded"] == [1, 2]
    assert mi is not None and rest is not None
    assert mi[0].shape[0] == 18
    assert rest[0].shape[0] == 10
    assert np.bincount(mi[3]).tolist() == [8, 10]
    assert np.bincount(rest[3]).tolist() == [4, 6]

    for subject in ("1", "2"):
        mi_stats = report["subjects"][subject]["mi"]
        assert mi_stats["decoded_runs"] == [4, 8, 12]
        assert mi_stats["both_classes"] is True
        assert mi_stats["complete"] is True
        assert mi_stats["classes"] == {"0": 4, "1": 5}
        assert mi_stats["runs"]["4"] == {
            "run": 4,
            "path": str(ablation._eegbci_run_path(raw_dir, int(subject), 4)),
            "present": True,
            "decoded": True,
            "trials": 4,
            "per_class": {"0": 3, "1": 1},
        }
        assert mi_stats["runs"]["8"]["per_class"] == {"0": 0, "1": 2}
        assert mi_stats["runs"]["12"]["per_class"] == {"0": 1, "1": 2}

        rest_stats = report["subjects"][subject]["rest"]
        assert rest_stats["decoded_runs"] == [1, 2]
        assert rest_stats["both_classes"] is True
        assert rest_stats["complete"] is True
        assert rest_stats["runs"]["1"]["trials"] == 2
        assert rest_stats["runs"]["1"]["per_class"] == {"0": 2, "1": 0}
        assert rest_stats["runs"]["2"]["trials"] == 3
        assert rest_stats["runs"]["2"]["per_class"] == {"0": 0, "1": 3}
        assert rest_stats["classes"] == {"0": 2, "1": 3}
    json.dumps(report)


def test_corrupt_partial_low_sfreq_and_one_class_are_incomplete_but_count_decoded(
    tmp_path, monkeypatch
):
    ablation = _ablation()
    coverage = _coverage()
    raw_dir = tmp_path / "raw"
    _forbid_downloads(monkeypatch, ablation)

    paths = {
        run: ablation._eegbci_run_path(raw_dir, 1, run)
        for run in (1, 2, 4, 8, 12)
    }
    for run in (2, 4, 8, 12):
        paths[run].parent.mkdir(parents=True, exist_ok=True)
        paths[run].write_bytes(b"placeholder")
    # Rest run 1 exists only as a .part download, so the EDF is missing.
    Path(str(paths[1]) + ".part").write_bytes(b"partial")

    def fake_read(edf_path):
        path = Path(edf_path)
        if path == paths[4]:
            raise OSError("truncated edf header")
        if path == paths[8]:
            return FakeRaw(sfreq=128.0, mi_codes=[0, 1])
        if path == paths[12]:
            return FakeRaw(mi_codes=[0, 0])
        if path == paths[2]:
            return FakeRaw(data=np.zeros((2, 160 * 8), dtype=np.float32))
        raise AssertionError(str(path))

    _install_decoder(monkeypatch, ablation, fake_read)
    mi, rest, report = coverage.load_datasets(
        ablation, [1], raw_dir, [4, 8, 12], [1, 2], offline=True
    )

    assert report["complete"] is False
    assert mi is not None and rest is not None
    assert mi[3].tolist() == [0, 0]
    assert len(mi[3]) == 2
    assert rest[3].tolist() == [1, 1]

    assert str(paths[1]) in report["missing_files"]
    assert str(paths[4]) not in report["missing_files"]
    assert str(paths[8]) not in report["missing_files"]
    assert "S001R01.edf.part" not in json.dumps(report["requested_files"])
    errors = {(row["task"], row["run"]): row["error"] for row in report["failures"]}
    assert "truncated edf header" in errors[("mi", 4)]
    assert "159 Hz" in errors[("mi", 8)]
    assert ("rest", 1) not in errors

    mi_stats = report["subjects"]["1"]["mi"]
    assert mi_stats["runs"]["4"]["present"] is True
    assert mi_stats["runs"]["4"]["decoded"] is False
    assert mi_stats["runs"]["4"]["trials"] == 0
    assert mi_stats["runs"]["8"]["present"] is True
    assert mi_stats["runs"]["8"]["decoded"] is False
    assert mi_stats["runs"]["12"]["decoded"] is True
    assert mi_stats["runs"]["12"]["per_class"] == {"0": 2, "1": 0}
    assert mi_stats["decoded_runs"] == [12]
    assert mi_stats["both_classes"] is False
    assert mi_stats["complete"] is False

    rest_stats = report["subjects"]["1"]["rest"]
    assert rest_stats["runs"]["1"]["present"] is False
    assert rest_stats["runs"]["1"]["decoded"] is False
    assert rest_stats["runs"]["2"]["decoded"] is True
    assert rest_stats["runs"]["2"]["per_class"] == {"0": 0, "1": 2}
    assert rest_stats["decoded_runs"] == [2]
    assert rest_stats["classes"] == {"0": 0, "1": 2}
    assert rest_stats["both_classes"] is False
    assert rest_stats["complete"] is False
    assert report["subject_set_check"]["ok"] is True
    json.dumps(report)


def test_online_download_failures_are_recorded_in_coverage(tmp_path, monkeypatch):
    ablation = _ablation()
    coverage = _coverage()
    raw_dir = tmp_path / "raw"

    def fake_download(subjects, runs, raw_dir, workers=8, failures=None):
        if failures is not None:
            for subject in subjects:
                failures[int(subject)] = "network down"
        return {}

    monkeypatch.setattr(ablation, "_download_subjects_parallel", fake_download)
    monkeypatch.setattr(
        ablation,
        "_read_and_standardize_raw",
        lambda path: (_ for _ in ()).throw(AssertionError("no file should decode")),
    )
    mi, rest, report = coverage.load_datasets(
        ablation, [1], raw_dir, [4], [1, 2], offline=False
    )

    assert mi is None and rest is None
    assert report["complete"] is False
    assert report["offline"] is False
    assert report["missing_files"]
    errors = [(row["task"], row["subject"], row["error"]) for row in report["failures"]]
    assert ("mi", 1, "network down") in errors
    assert ("rest", 1, "network down") in errors
    json.dumps(report)


def test_existing_loader_callers_still_work_and_raise_without_epochs(tmp_path, monkeypatch):
    ablation = _ablation()
    _forbid_downloads(monkeypatch, ablation)
    _make_files(tmp_path / "raw", ablation, [1], [1, 2, 4, 8, 12])

    def fake_read(edf_path):
        name = Path(edf_path).name
        if name.endswith("R04.edf"):
            return FakeRaw(mi_codes=[0, 1])
        if name.endswith("R08.edf") or name.endswith("R12.edf"):
            return FakeRaw(mi_codes=[0, 1])
        if name.endswith("R01.edf"):
            return FakeRaw(data=np.zeros((2, 160 * 8), dtype=np.float32))
        if name.endswith("R02.edf"):
            return FakeRaw(data=np.zeros((2, 160 * 8), dtype=np.float32))
        raise AssertionError(name)

    _install_decoder(monkeypatch, ablation, fake_read)
    # Offline public wrappers preserve the legacy 5-tuple contract.
    mi = ablation.load_probe_dataset(
        probe_subjects=[1],
        raw_dir=tmp_path / "raw",
        runs=(4, 8, 12),
        offline=True,
    )
    rest = ablation.load_rest_probe_dataset(
        probe_subjects=[1],
        raw_dir=tmp_path / "raw",
        runs=(1, 2),
        offline=True,
    )
    assert len(mi) == 5 and len(rest) == 5
    assert mi[3].tolist().count(0) == 3 and mi[3].tolist().count(1) == 3
    assert rest[3].tolist().count(0) == 2 and rest[3].tolist().count(1) == 2

    empty_dir = tmp_path / "empty"
    with pytest.raises(RuntimeError, match="No probe epochs were loaded"):
        ablation.load_probe_dataset(
            probe_subjects=[1], raw_dir=empty_dir, runs=(4,), offline=True
        )
    with pytest.raises(RuntimeError, match="No eyes-open/closed epochs"):
        ablation.load_rest_probe_dataset(
            probe_subjects=[1], raw_dir=empty_dir, runs=(1,), offline=True
        )


def test_existing_online_loader_path_uses_downloader(tmp_path, monkeypatch):
    ablation = _ablation()
    raw_dir = tmp_path / "raw"
    _make_files(raw_dir, ablation, [1], [1, 2, 4, 8, 12])
    calls = []

    def fake_download(subjects, runs, raw_dir, workers=8, failures=None):
        calls.append((list(subjects), list(runs)))
        return {
            1: [str(ablation._eegbci_run_path(raw_dir, 1, run)) for run in runs]
        }

    def fake_read(edf_path):
        name = Path(edf_path).name
        if name.endswith("R04.edf"):
            return FakeRaw(mi_codes=[0, 1])
        if name.endswith("R01.edf"):
            return FakeRaw(data=np.zeros((2, 160 * 8), dtype=np.float32))
        raise AssertionError(name)

    monkeypatch.setattr(ablation, "_download_subjects_parallel", fake_download)
    _install_decoder(monkeypatch, ablation, fake_read)
    mi = ablation.load_probe_dataset(
        probe_subjects=[1], raw_dir=raw_dir, runs=(4,)
    )
    rest = ablation.load_rest_probe_dataset(
        probe_subjects=[1], raw_dir=raw_dir, runs=(1,)
    )
    assert calls == [([1], [4]), ([1], [1])]
    assert mi[3].tolist() == [0, 1]
    assert rest[3].tolist() == [0, 0]
