import re

# per-point tok/s series (steady state = last 3 logged steps)
print("== throughput per point")
for x in ['x1','x2','x4']:
    try:
        vals = [int(m) for m in re.findall(r'tok/s=(\d+)', open(f'/root/NeoBERT/logs/rcist/sweep/{x}.log', errors='replace').read())]
        steady = vals[-3:] if len(vals) >= 3 else vals
        print(f"{x}: steady_mean={sum(steady)/len(steady):.0f} series={vals}")
    except FileNotFoundError:
        print(x, 'missing')

# vram sampler: rows grouped by == epoch; parse two gpu rows
print("== vram peak per gpu (whole sweep)")
rows = open('/root/NeoBERT/logs/rcist/sweep/vram.log', errors='replace').read()
peaks = {}
mems = []
for line in rows.splitlines():
    m = re.match(r'^(\d)\s+MTT.*?(\d+)%\s+(\d+)MiB', line)
    if m:
        g, u, mem = int(m.group(1)), int(m.group(2)), int(m.group(3))
        peaks[g] = max(peaks.get(g, 0), mem)
        mems.append((g, mem))
for g in sorted(peaks):
    xs = [mem for gg, mem in mems if gg == g]
    print(f"GPU{g}: peak={peaks[g]}MiB mean={sum(xs)/len(xs):.0f}MiB n={len(xs)}")
