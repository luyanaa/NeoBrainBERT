"""Measure an authorized local recording with the 057 signal and loader recipe.

python -m neobert.eeg.waveform_bench nmt /path/to/file.edf
python -m neobert.eeg.waveform_bench hbn /path/to/file.set
python -m neobert.eeg.waveform_bench tuh_tueg /path/to/file.edf
"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
import yaml
from torch.utils.data import DataLoader

from .data import EEGCollator
from .preprocess import PreprocessConfig, preprocess_and_qc
from .shards import ShardWriter, ShardedEEGDataset
from .sources import iter_mne_records


def measure(dataset, path, config, seconds, workers):
    source = next(s for s in config['sources'] if s['dataset_id'] == dataset)
    rec = next(iter_mne_records([path], dataset_id=dataset, subject_id='bench', max_seconds=seconds,
                                reference_type=source['reference_type'], coords=source.get('coords') == 'montage',
                                exclude_channels=source.get('exclude_channels')))
    cfg = PreprocessConfig(**config['stream']['preprocess'])
    qc = preprocess_and_qc(rec.signal, rec.sfreq, reference_type=rec.reference_type, config=cfg)
    with TemporaryDirectory() as tmp:
        for codec, shuffle in [('none', False), ('zstd', False), ('zstd', True)]:
            root = Path(tmp) / f'{codec}-{shuffle}'
            writer = ShardWriter(root, config=cfg, compression=codec, delta_encode=True, shuffle_encode=shuffle)
            count = writer.add_record(None, rec.channel_names, rec.sfreq, dataset_id=dataset, subject_id='bench',
                                      split='train', qc_result=qc, coords=rec.coords, reference_type=rec.reference_type)
            writer.finalize()
            if not count:
                raise ValueError('no QC-passing windows')
            size = sum(row['size_bytes'] for row in writer.shard_index_rows)
            if codec == 'none':
                baseline = size
            ds = ShardedEEGDataset(root, patch_samples=128, patch_stride=128)
            loader = DataLoader(ds, batch_size=4, collate_fn=EEGCollator(), num_workers=workers,
                                shuffle=True, generator=torch.Generator().manual_seed(57))
            start = perf_counter()
            samples = sum(batch['patches'].shape[0] for batch in loader)
            elapsed = perf_counter() - start
            print(json.dumps(dict(dataset=dataset, channels=len(rec.channel_names), windows=samples,
                                  codec=codec, shuffle=shuffle, payload_bytes=size, ratio=baseline / size,
                                  windows_per_second=samples / elapsed)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset')
    parser.add_argument('path', type=Path)
    parser.add_argument('--config', type=Path, default=Path('conf/eeg_stream_057.yaml'))
    parser.add_argument('--seconds', type=float, default=120)
    parser.add_argument('--workers', type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    measure(args.dataset, args.path, yaml.safe_load(args.config.read_text()), args.seconds, args.workers)
