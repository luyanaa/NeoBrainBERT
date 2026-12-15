# GPU efficiency time-series snapshot: parse gpu.log sidecar + current tensorboard
import re, glob

# gpu.log: == epoch lines then rows like "0    MTT S4000   |...|86%   9419MiB(49152MiB)"
rows = []
epoch = None
for line in open('/root/NeoBERT/logs/rcist/R4/gpu.log', errors='replace'):
    m = re.match(r'^== (\d+)', line.strip())
    if m: epoch = int(m.group(1)); continue
    m = re.match(r'^(\d)\s+MTT.*?\|(\d+)%\s+(\d+)MiB\((\d+)MiB\)', line)
    if m and epoch:
        rows.append((epoch, int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))))

per_gpu = {}
for ep, gpu, util, mem, cap in rows:
    per_gpu.setdefault(gpu, []).append((util, mem))
for gpu in sorted(per_gpu):
    xs = per_gpu[gpu]
    utils = [x[0] for x in xs]
    mems = [x[1] for x in xs]
    print(f"GPU{gpu}: n={len(xs)} util mean={sum(utils)/len(utils):.0f}% min={min(utils)}% max={max(utils)}% "
          f"| vram mean={sum(mems)/len(mems):.0f}MiB max={max(mems)}MiB of 49152 ({100*max(mems)/49152:.1f}%)")
print(f"samples_span={len(rows)//2 if rows else 0} epochs")
