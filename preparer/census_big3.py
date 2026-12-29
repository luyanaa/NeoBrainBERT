#!/usr/bin/env python3
"""S3 census for MIPDB (fcp-indi), LEMON (ds000221), HBN releases (ds005505-ds005515).
Lists formats/sizes/subject counts without downloading data."""
import sys
from collections import Counter
sys.path.insert(0, '/home/debian/data/eeg_work')
import batch as B

c = B.s3_client()

def census(bucket, prefix, label, max_rows=12):
    exts = Counter(); sizes = Counter(); n = 0; total = 0
    subjects = set()
    try:
        for page in c.get_paginator('list_objects_v2').paginate(Bucket=bucket, Prefix=prefix):
            for o in page.get('Contents', []):
                k = o['Key']; low = k.lower()
                n += 1; total += o['Size']
                name = k.split('/')[-1]
                ext = '.' + name.split('.')[-1].lower() if '.' in name else '(none)'
                exts[ext] += 1; sizes[ext] += o['Size']
                parts = k.split('/')
                for p in parts:
                    if p.startswith('sub-'):
                        subjects.add(p)
        print(f'=== {label} ===')
        print(f'  files={n} total={total/1e9:.1f} GB subjects={len(subjects)}')
        for ext, cnt in exts.most_common(max_rows):
            print(f'  {ext:10s} n={cnt:6d}  {sizes[ext]/1e9:8.2f} GB')
    except Exception as e:
        print(f'=== {label} === ERROR: {str(e)[:200]}')
    return exts, sizes, total, len(subjects)

# MIPDB: fcp-indi bucket
census('fcp-indi', 'data/Projects/EEG_Eyetracking_CMI_data/', 'MIPDB fcp-indi CMI EEG')

# LEMON: openneuro ds000221 — full census by extension
census('openneuro.org', 'ds000221/', 'LEMON ds000221 (all)')

# HBN releases
for ds in ['ds005505', 'ds005506', 'ds005507', 'ds005508', 'ds005509', 'ds005510',
           'ds005511', 'ds005512', 'ds005513', 'ds005514', 'ds005515']:
    census('openneuro.org', f'{ds}/', f'HBN {ds}')
