import glob, collections
import pyarrow.parquet as pq
root = '/root/NeoBERT/data/rcist/static'
files = sorted(glob.glob(root + '/manifests/*/*/*.parquet'))
print('manifests', len(files), flush=True)
t0 = pq.read_table(files[0])
print('columns', t0.column_names, flush=True)
rows = t0.to_pylist()
print('sample', rows[0], flush=True)
counts = collections.Counter()
per_bucket = collections.defaultdict(collections.Counter)
for f in files:
    t = pq.read_table(f)
    for r in t.to_pylist():
        nc = r.get('n_channels')
        if nc is None:
            nc = r.get('channels')
        b = r.get('channel_bucket')
        counts[int(nc)] += 1
        per_bucket[int(b)][int(nc)] += 1
print('total_windows', sum(counts.values()), flush=True)
print('n_channels_counts', sorted(counts.items()), flush=True)
for b in sorted(per_bucket):
    print('bucket', b, sorted(per_bucket[b].items()), flush=True)
