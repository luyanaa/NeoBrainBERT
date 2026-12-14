import json

import pytest
import torch

from neobert.eeg.cache import ShardCache
from neobert.eeg.import_shards import import_snapshot
from neobert.eeg.shards import ShardedEEGDataset, _sha256_file
from .test_eeg_streaming import _producer_config
from neobert.eeg.producer import Producer


def test_import_compressed_snapshot_is_atomic_and_governed(tmp_path):
    cfg = _producer_config(tmp_path, n_subjects=6, gen_hours=10, val_hours=10)
    cfg["stream"].update(compression="zstd", compression_shuffle=True)
    with Producer(cfg) as producer:
        assert producer.run() == 1
        source = producer.cache.advance_generation(0).resolve()
    digest = _sha256_file(source / "build_meta.json")
    target = tmp_path / "imported"
    stream = dict(cfg["stream"], cache_dir=str(target))
    with pytest.raises(ValueError, match="governance"):
        import_snapshot(source, dict(stream, heldout_datasets=["synthetic"]), digest)
    assert not target.exists()
    with pytest.raises(ValueError, match="SHA-256"):
        import_snapshot(source, stream, "0" * 64)
    assert not target.exists()
    view = import_snapshot(source, stream, digest)
    before = ShardedEEGDataset(source)
    after = ShardedEEGDataset(view)
    assert len(after) == len(before) > 0
    for i in range(len(before)):
        assert torch.equal(before[i]["patches"], after[i]["patches"])
        assert before[i]["subject_id"] == after[i]["subject_id"]
    with ShardCache(target, quota_bytes=stream["quota_bytes"]) as cache:
        assert cache.current_generation == 0
        assert cache.try_advance() is None
    assert json.loads((target / "producer_state.json").read_text())["finished"]
    with pytest.raises(FileExistsError):
        import_snapshot(source, stream, digest)


@pytest.mark.parametrize("fault", ["index", "overlap", "window_count", "raw_size", "version"])
def test_reject_inconsistent_external_footer(tmp_path, fault):
    from neobert.eeg import shardcodec as codec

    entries = [(0, 4, 8, 1), (4, 4, 8, 1)]
    if fault == "overlap":
        entries[1] = (3, 5, 8, 1)
    if fault == "raw_size":
        entries[0] = (0, 4, 7, 1)
    index = codec.pack_index(entries)
    footer = codec.FOOTER_STRUCT.pack(
        codec.MAGIC, 3 if fault == "version" else 1, codec.CODEC_ZLIB, 0,
        2, 3 if fault == "window_count" else 2, 8, 2**60 if fault == "index" else len(index),
    )
    path = tmp_path / "bad.bin"
    path.write_bytes(b"abcdefgh" + index + footer)
    with pytest.raises(ValueError):
        codec.read_compressed_header(path)
