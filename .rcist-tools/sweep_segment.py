import re, os

# run boundaries from log mtimes (creation ~ start, mtime ~ end); order x1<x2<x4<x8
bounds = {}
for x in ['x1','x2','x4','x8']:
    p = f'/root/NeoBERT/logs/rcist/sweep/{x}.log'
    if os.path.exists(p):
        st = os.stat(p)
        bounds[x] = (int(st.st_ctime), int(st.st_mtime))
for x in sorted(bounds, key=lambda k: bounds[k][0]):
    print(x, 'ctime..mtime', bounds[x][0], bounds[x][1], 'dur', bounds[x][1]-bounds[x][0])

# parse vram.log entries with epoch
rows = []
epoch = None
for line in open('/root/NeoBERT/logs/rcist/sweep/vram.log', errors='replace'):
    m = re.match(r'^== (\d+)', line.strip())
    if m: epoch = int(m.group(1)); continue
    m = re.match(r'^(\d)\s+MTT.*?(\d+)%\s+(\d+)MiB', line)
    if m and epoch:
        rows.append((epoch, int(m.group(1)), int(m.group(2)), int(m.group(3))))

print('== per-point stats (gpu0/1 merged)')
for x in sorted(bounds, key=lambda k: bounds[k][0]):
    t0, t1 = bounds[x]
    sel = [(g,u,mem) for ep,g,u,mem in rows if t0-30 <= ep <= t1+5]
    if not sel:
        print(x, 'no samples'); continue
    us = [u for _,u,_ in sel]; mems = [mem for _,_,mem in sel]
    print(f"{x}: n={len(sel)} util mean={sum(us)/len(us):.0f}% max={max(us)}% | vram mean={sum(mems)/len(mems):.0f} peak={max(mems)}MiB")
