# loss sequence equality check across R0 arms (bitwise determinism proof)
import re
sigs = {}
for arm in ['D0','D1','D2clean','D3','D4','D5']:
    try:
        lines = open(f'/root/NeoBERT/logs/rcist/R0-{arm}.log', errors='replace').read()
        sigs[arm] = re.findall(r'loss=([\d.]+) jepa', lines)
    except FileNotFoundError:
        sigs[arm] = []
base = sigs.get('D0', [])
diffs = {a: sum(1 for x, y in zip(sigs[a], base) if x != y) for a in sigs}
print('diffs-vs-D0:', diffs)
