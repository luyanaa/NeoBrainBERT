#!/usr/bin/env python3
"""fcp-indi bucket: locate MPI_LEMON EEG and MIPDB subfolder structure."""
import sys
from collections import Counter
sys.path.insert(0, '/home/debian/data/eeg_work')
import batch as B

c = B.s3_client()

print('=== fcp-indi data/Projects/ top-level ===')
try:
    r = c.list_objects_v2(Bucket='fcp-indi', Prefix='data/Projects/', Delimiter='/')
    for p in r.get('CommonPrefixes', []):
        print(' ', p['Prefix'])
except Exception as e:
    print('ERR', str(e)[:150])

print('=== fcp-indi data/Projects/MPI_LEMON* search ===')
for prefix in ['data/Projects/MPI_LEMON', 'data/Projects/LEMON', 'data/Projects/MPI_LEMON_EEG']:
    try:
        r = c.list_objects_v2(Bucket='fcp-indi', Prefix=prefix, MaxKeys=20)
        keys = [o['Key'] for o in r.get('Contents', [])]
        print(f'{prefix}: {len(keys)} keys (truncated)', keys[:5])
    except Exception as e:
        print(prefix, 'ERR', str(e)[:100])

print('=== MIPDB subfolder structure (delimiter) ===')
try:
    r = c.list_objects_v2(Bucket='fcp-indi', Prefix='data/Projects/EEG_Eyetracking_CMI_data/', Delimiter='/')
    for p in r.get('CommonPrefixes', [])[:30]:
        print(' ', p['Prefix'])
    print(' top-level files:', [o['Key'].split('/')[-1] for o in r.get('Contents', [])][:10])
except Exception as e:
    print('ERR', str(e)[:150])
