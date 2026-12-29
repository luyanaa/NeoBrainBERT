#!/usr/bin/env python3
"""LEMON filename-pattern census + HBN smallest-.set probe."""
import sys
from collections import Counter
sys.path.insert(0, '/home/debian/data/eeg_work')
import batch as B

c = B.s3_client()

# --- LEMON: full filename patterns (last two extensions) ---
print('=== LEMON ds000221 filename patterns ===')
pats = Counter(); sizes = Counter()
smallest = {}
for page in c.get_paginator('list_objects_v2').paginate(Bucket='openneuro.org', Prefix='ds000221/'):
    for o in page.get('Contents', []):
        k = o['Key']; name = k.split('/')[-1]
        parts = name.split('.')
        pat = '.'.join(parts[-2:]) if len(parts) >= 2 else name
        # generalize subject IDs
        import re
        pat = re.sub(r'sub-[A-Za-z0-9]+', 'sub-X', pat)
        pat = re.sub(r'run-\d+', 'run-N', pat)
        pat = re.sub(r'ses-\w+', 'ses-X', pat)
        pats[pat] += 1; sizes[pat] += o['Size']
        if pat not in smallest or o['Size'] < smallest[pat][1]:
            smallest[pat] = (k, o['Size'])
for pat, cnt in pats.most_common(15):
    print(f'  {pat:60s} n={cnt:5d} {sizes[pat]/1e9:8.2f} GB  smallest={smallest[pat][1]/1e6:.1f}MB')
import json
json.dump({p: smallest[p] for p in smallest}, open('/home/debian/data/eeg_work/lemon_smallest.json', 'w'), indent=1)

# --- HBN ds005510: find smallest .set ---
print('=== HBN ds005510 smallest .set ===')
best = None
n_set = 0
for page in c.get_paginator('list_objects_v2').paginate(Bucket='openneuro.org', Prefix='ds005510/'):
    for o in page.get('Contents', []):
        if o['Key'].lower().endswith('.set'):
            n_set += 1
            if best is None or o['Size'] < best[1]:
                best = (o['Key'], o['Size'])
print('n .set:', n_set, 'smallest:', best)
json.dump({'key': best[0], 'size': best[1]}, open('/home/debian/data/eeg_work/hbn_smallest.json', 'w'))
