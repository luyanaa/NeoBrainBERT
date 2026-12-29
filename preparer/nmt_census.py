import glob, warnings, logging, json
from collections import Counter
warnings.filterwarnings('ignore'); logging.disable(logging.CRITICAL)
import mne
files = sorted(glob.glob('mirrors/nmt/extracted/**/*.edf', recursive=True))
sfreqs = Counter(); chc = Counter(); namesets = Counter(); durs = []
bad = []
for i, f in enumerate(files):
    try:
        raw = mne.io.read_raw_edf(f, preload=False, verbose='ERROR')
        sfreqs[raw.info['sfreq']] += 1
        chc[len(raw.ch_names)] += 1
        namesets[tuple(sorted(raw.ch_names))] += 1
        durs.append(raw.n_times / raw.info['sfreq'])
    except Exception as e:
        bad.append((f, str(e)[:100]))
    if (i + 1) % 500 == 0:
        print(f'{i+1}/{len(files)}', flush=True)
out = {
    'n_files': len(files),
    'sfreqs': dict(sfreqs),
    'ch_counts': dict(chc),
    'n_name_sets': len(namesets),
    'top_name_sets': [(list(s), c) for s, c in namesets.most_common(3)],
    'dur_min': min(durs) if durs else None,
    'dur_max': max(durs) if durs else None,
    'n_under_15s': sum(1 for d in durs if d < 15),
    'n_bad': len(bad),
    'bad_sample': bad[:5],
}
print(json.dumps(out, indent=1, default=str), flush=True)
json.dump(out, open('nmt_census.json', 'w'), indent=1, default=str)
