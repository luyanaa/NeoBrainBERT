import re, glob, statistics

def parse(path):
    out = []
    for line in open(path, errors='replace'):
        m = re.search(r'\[step (\d+)/(\d+)\][^\n]*tok/s=([\d.]+)', line)
        if m:
            out.append((int(m.group(1)), float(m.group(3))))
    return out

print("==ARMS")
for arm in ['D0','D1','D2clean','D3','D4','D5']:
    rows = parse(f'/root/NeoBERT/logs/rcist/R0-{arm}.log')
    if not rows:
        print(arm, 'no-data'); continue
    steady = [t for s,t in rows if s >= 10]
    print(arm, 'steps', len(rows), 'steady_mean', round(statistics.mean(steady),1), 'min', min(steady), 'max', max(steady))

print("==LOSS-MATCH")
sigs = {}
for arm in ['D0','D1','D2clean','D3','D4','D5']:
    lines = open(f'/root/NeoBERT/logs/rcist/R0-{arm}.log', errors='replace').read()
    sigs[arm] = re.findall(r'loss=([\d.]+) jepa', lines)
base = sigs['D0']
print('identical-to-D0:', {a: sigs[a] == base for a in sigs})

print("==RSS")
for arm in ['D0','D1','D3','D4','D5']:
    try:
        vals = [float(l.split()[1]) for l in open(f'/root/NeoBERT/logs/rcist/rss-{arm}.log') if len(l.split())==2]
        print(arm, 'peak_mib', round(max(vals),0), 'samples', len(vals))
    except FileNotFoundError:
        print(arm, 'no-rss-log')

print("==Z2")
try:
    z2 = open('/root/NeoBERT/logs/rcist/zero2-dynbatch.log', errors='replace').read()
    steps = re.findall(r'\[step (\d+)/24\]', z2)
    losses = re.findall(r'loss=([\d.]+)', z2)
    tb = z2.count('Traceback')
    ema = re.findall(r'ema', z2.lower())
    print('step_lines', len(steps), 'last', steps[-1] if steps else '-', 'finite', all(float(l)==float(l) for l in losses), 'tracebacks', tb)
    print('z2_tail:', re.sub(r'\s+',' ', z2[-300:])[:260])
except FileNotFoundError:
    print('no z2 log yet')
print("==DONE")
