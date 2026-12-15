import re, glob

def parse_gpu(path):
    rows = []
    epoch = None
    for line in open(path, errors='replace'):
        m = re.match(r'^== (\d+)', line.strip())
        if m: epoch = int(m.group(1)); continue
        m = re.match(r'^(\d)\s+MTT.*?\|(\d+)%\s+(\d+)MiB\((\d+)MiB\)', line)
        if m and epoch:
            rows.append((epoch, int(m.group(1)), int(m.group(2)), int(m.group(3))))
    return rows

rows = parse_gpu('/root/NeoBERT/logs/rcist/R4/gpu.log')
active = [r for r in rows if r[2] > 5]
idle = [r for r in rows if r[2] <= 5]
if active:
    u = [r[2] for r in active]; mem = [r[3] for r in active]
    print(f"ACTIVE n={len(active)} util mean={sum(u)/len(u):.0f}% min={min(u)}% max={max(u)}% | vram mean={sum(mem)/len(mem):.0f} max={max(mem)}MiB")
if idle:
    print(f"IDLE   n={len(idle)} (trainer restart gaps) share={100*len(idle)/len(rows):.0f}%")

# vmstat host stats over same window
vs = []
epoch = None
for line in open('/root/NeoBERT/logs/rcist/R4/vmstat.log', errors='replace'):
    m = re.match(r'^== (\d+)', line.strip())
    if m: epoch = int(m.group(1)); continue
    cols = line.split()
    if epoch and len(cols) >= 16 and cols[0].isdigit():
        vs.append((epoch, int(cols[12])+int(cols[13]), int(cols[15]), int(cols[3])//1024))
if vs:
    cpu = [v[1] for v in vs]; iow = [v[2] for v in vs]; free = [v[3] for v in vs]
    print(f"HOST cpu us+sy mean={sum(cpu)/len(cpu):.0f}% | io_wait mean={sum(iow)/len(iow):.1f}% max={max(iow)}% | mem_free mean={sum(free)/len(free):.0f}GiB")

# tensorboard perf scalars from the resumed run
try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator('/root/NeoBERT/logs/rcist/STATIC/train/neobert-eeg', size_guidance={'scalars': 0})
    acc.Reload()
    tags = acc.Tags().get('scalars', [])
    def series(tag):
        return [(e.step, e.value) for e in acc.Scalars(tag)] if tag in tags else []
    for tag in ['performance/global_valid_tokens_per_sec', 'performance/padding_efficiency',
                'performance/step_seconds_p50', 'performance/loader_wait_seconds', 'tokens_per_sec']:
        s = series(tag)
        if s:
            vals = [v for _, v in s]
            print(f"TB {tag}: n={len(vals)} mean={sum(vals)/len(vals):.3f} last={vals[-1]:.3f}")
    print('TB tags available:', len(tags))
except Exception as e:
    print('tb err', type(e).__name__, str(e)[:100])
