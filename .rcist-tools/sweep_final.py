import re

rows = []
epoch, tag = None, None
for line in open('/root/NeoBERT/logs/rcist/sweep/vram2.log', errors='replace'):
    m = re.match(r'^== (START|END)-(x\d) (\d+)', line.strip())
    if m:
        tag = m.group(2) if m.group(1) == 'START' else None
        continue
    m = re.match(r'^== (\d+)', line.strip())
    if m: continue
    m = re.match(r'^(\d)\s+MTT.*?(\d+)%\s+(\d+)MiB', line)
    if m and tag:
        rows.append((tag, int(m.group(1)), int(m.group(2)), int(m.group(3))))

per = {}
for tag, g, u, mem in rows:
    per.setdefault(tag, []).append((u, mem))
for tag in sorted(per):
    us = [x[0] for x in per[tag]]; mems = [x[1] for x in per[tag]]
    print(f"{tag}: n={len(us)} util mean={sum(us)/len(us):.0f}% | vram mean={sum(mems)/len(mems):.0f} peak={max(mems)}MiB")
