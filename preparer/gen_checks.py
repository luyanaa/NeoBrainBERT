import json

datasets = json.load(open('/home/debian/data/eeg_work/datasets.json'))

def check_cmd(d):
    k, i = d['kind'], d['id']
    if k == 'openneuro':
        return f"curl -s -o /dev/null -w '%{{http_code}}' --max-time 25 'https://openneuro.org.s3.amazonaws.com/?list-type=2&prefix={i}/&max-keys=2'"
    if k == 'zenodo':
        return f"curl -s -o /dev/null -w '%{{http_code}}' --max-time 25 'https://zenodo.org/api/records/{i}'"
    if k == 'figshare':
        return f"curl -s -o /dev/null -w '%{{http_code}}' --max-time 25 'https://api.figshare.com/v2/articles/{i}'"
    if k == 'figshare_collection':
        return f"curl -s -o /dev/null -w '%{{http_code}}' --max-time 25 'https://api.figshare.com/v2/collections/{i}/articles'"
    if k == 'osf':
        return f"curl -s -o /dev/null -w '%{{http_code}}' --max-time 25 'https://api.osf.io/v2/nodes/{i}/files/'"
    if k == 'physionet':
        return f"curl -s -o /dev/null -w '%{{http_code}}' --max-time 25 'https://physionet.org/content/{i}/1.0.0/RECORDS'"
    if k == 'nemar':
        return f"curl -s -o /dev/null -w '%{{http_code}}' --max-time 30 -r 0-100 '{d['url']}'"
    if k == 'github':
        return f"curl -s -o /dev/null -w '%{{http_code}}' --max-time 25 'https://api.github.com/repos/{i}'"
    if k == 'wasabi':
        return f"curl -s -o /dev/null -w '%{{http_code}}' --max-time 25 -r 0-100 '{d['url']}'"
    if k == 'dataverse':
        return f"curl -s -o /dev/null -w '%{{http_code}}' --max-time 25 -r 0-100 '{d['url']}'"
    if k == 's3':
        return f"curl -s -o /dev/null -w '%{{http_code}}' --max-time 25 'https://fcp-indi.s3.amazonaws.com/?list-type=2&prefix=data/Projects/EEG_Eyetracking_CMI_data/&max-keys=2'"
    return f"curl -s -o /dev/null -w '%{{http_code}}' --max-time 25 -L '{d['url']}'"

with open('/home/debian/data/eeg_work/checks.txt', 'w') as f:
    for d in datasets:
        f.write(f"{d['row']}\t{d['name']}\t{check_cmd(d)}\n")
print(f"{len(datasets)} checks written")
