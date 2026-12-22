#!/usr/bin/env python3
"""Completion statistics for the original 81-row dataset table.
Row-by-row classification is explicit and auditable; edit CATEGORIES as state changes.
Categories: done, in_pipeline, heldout, ineligible, phaseC, registration, unreachable, pending
"""
import json

rows = json.load(open('/home/debian/data/eeg_work/datasets.json'))
by_row = {r['row']: r for r in rows}

# row -> (category, note). Rows not listed here default to 'pending'.
C = {
    # ---- DONE this session (strict-verified in corpus/) ----
    3:  ('done', 'TDBrain (registration; password provided) 23628win'),
    9:  ('done', 'ds005385 Lifespan 39462win (streaming, just finished)'),
    11: ('done', 'NMT 40848win (user-approved x1000)'),
    38: ('done', 'Ofner/UpperLimb = same Zenodo 834976 as row 39 (duplicate rows, 1 dataset)'),
    39: ('done', 'Ofner 5905win (duplicate of row 38)'),
    44: ('done', 'Chang2025 7234win'),
    63: ('done', 'ds003751 DENS 993win (9/40 subj; upstream corrupt fdt quarantined)'),
    71: ('done', 'PURSUE x6 accessions 68544win total'),
    78: ('done', 'ds003061 SPIS 1911win'),
    80: ('done', 'Meditation 6600win (user-approved BioSemi64 coords)'),
    83: ('done', 'ds008875 3449win'),
    84: ('done', 'ds009198 8892win'),
    92: ('done', 'ds008809 7835win'),
    94: ('done', 'ds003825 THINGS-EEG 10913win (streaming)'),
    103: ('done', 'ds003774 MUSIN-G 1937win'),
    104: ('done', 'ds002721 Affective Music 6227win'),
    105: ('done', 'ds006465 3M-CPSEED 6548win'),
    112: ('done', 'ds002778 581win'),
    113: ('done', 'ds006036 1757win'),
    123: ('done', 'ds004504+ds003490 4542+3019win (one row, two accessions)'),
    126: ('done', 'ds007020 943win'),
    129: ('done', 'ds007526 4570win'),
    # ---- DONE pre-session (marked in original table; artifacts NOT on this machine) ----
    36: ('done_presession', 'Kaya: table says compressed 3757win; artifacts not on this machine'),
    127: ('done_presession', 'ds008896: table says compressed 1383win; artifacts not on this machine'),
    130: ('done_presession', 'ds008115: table says compressed 2029win; artifacts not on this machine'),
    # ---- IN PIPELINE now ----
    91: ('done', 'ds003626 Inner Speech 3092win (user-prescribed BioSemi128->19ch spline interpolation)'),
    85: ('in_pipeline', 'ds004718 Le Petit Prince: next in batch round3 queue'),
    69: ('in_pipeline', 'ds004621 Nencki: wave-1 streaming started (corpus growing)'),
    128: ('in_pipeline', 'ds005280 Laser pain: wave-1 queue after ds004621'),
    46: ('in_pipeline', 'ds007221 Cross-Env MI: wave-1 queue'),
    89: ('in_pipeline', 'ds005170 Chisco: wave-2 queue'),
    87: ('in_pipeline', 'ds004952 ChineseEEG: wave-2 queue'),
    # ---- HELD-OUT (protocol exclusion list: forbidden for pretraining) ----
    27: ('heldout', 'BCI IV-2a (bnci2014_001/bcic_2a in heldout list)'),
    25: ('heldout', 'ISRUC-Sleep (isruc_sleep in heldout list)'),
    139: ('heldout', 'Sleep-EDF (sleep_edf in heldout list)'),
    108: ('heldout', 'CHB-MIT (chb_mit in heldout list)'),
    107: ('heldout', 'Siena (siena in heldout list)'),
    62: ('heldout', 'FACED (faced in heldout list; also Synapse registration)'),
    # ---- INELIGIBLE by protocol gates / policy ----
    18: ('ineligible', 'ds007358 Vianney2026: all EDFs native 128Hz < 200Hz gate'),
    125: ('ineligible', 'ds006923: 128Hz < 200Hz gate'),
    29: ('ineligible', 'PhysioNet MI eegmmidb: 160Hz < 200Hz gate'),
    24: ('ineligible', 'DOD-H/O: 8-12ch PSG < 19ch gate'),
    23: ('ineligible', 'BIDSleep: no EEG waveforms in dataset'),
    17: ('ineligible', 'HarMNqEEG: only cross-spectral tensors, no raw EEG'),
    82: ('ineligible', 'ds008768: author publish-hold warning (DO NOT USE)'),
    77: ('unreachable', 'TxState Dataverse: CloudFront 403 from this environment'),
    # ---- Phase C deferred (direct download but custom converter / decision needed) ----
    34: ('phaseC', 'Weibo: .mat, 8s trials < 15s window; trial-concat decision pending'),
    30: ('phaseC', 'OpenBMI: Wasabi .mat files'),
    32: ('phaseC', 'Cho2017: Wasabi .mat files'),
    40: ('phaseC', 'Zuo2025: 148 .mat files'),
    86: ('phaseC', 'ZuCo: OSF .mat files'),
    67: ('phaseC', 'Brain Invaders: zip+mat; table Zenodo IDs wrong'),
    97: ('phaseC', 'EEG-ImageNet: .pth torch tensors'),
    115: ('phaseC', 'UCI Alcoholism: text/CSV time series, custom parser needed'),
    68: ('phaseC', 'ERP Core: OSF subfolder structure, manifest-only Zenodo'),
    99: ('phaseC', 'FOODEEG ds007012: mixed bdf+set formats'),
    100: ('phaseC', 'OpenMIIR: repo contains no EEG data (code+audio cues only)'),
    15: ('phaseC', 'SzCORE: benchmark framework aggregating held-out sets, not new data'),
    8: ('phaseC', 'LEMON ds000221: 419GB total, EEG subset format uninvestigated (deferred)'),
    # ---- REGISTRATION required, not attempted ----
    6: ('registration', 'Cuban HBM: Synapse free account'),
    7: ('registration', 'BrainLat: Synapse free account'),
    33: ('registration', 'WAY-EEG-GAL: Kaggle; also duplicate of Grasp-and-Lift'),
    66: ('registration', 'BCI-NER: Kaggle competition rules'),
}

# ---- LATEST verified overlay (2026-12-22, this session's probing) ----
UPDATES = {
    8:  ('done', 'LEMON ds000221 14860win streaming+uploaded (was wrongly phaseC-deferred)'),
    55: ('done', 'ds005540 EmoEEG-MC 17756win streaming+uploaded (NEW source from user)'),
    130: ('ineligible', 'ValidPain2 ds008115 CONFIRMED 4ch@178Hz < gates (probed); table done-note WRONG'),
    127: ('ineligible', 'CLN3 ds008896 CONFIRMED epoched 51trials/set -> skip per policy; table note WRONG'),
    36: ('pending', 'Kaya: table done-note WRONG (no artifacts on machine); NEW source NEMAR nm001695 to probe'),
    102: ('ineligible', 'Auditory EEG CONFIRMED OpenBCI Ganglion 4ch@200Hz < 19ch gate (probed)'),
    5:  ('phaseC', 'MIPDB: EGI proprietary .raw/.mat, custom converter needed'),
    21: ('phaseC', 'DREAM: registry CSV only, real data in sub-libraries'),
    41: ('phaseC', 'Stieger: 598 .mat files ~480MB each, 377GB'),
    42: ('phaseC', 'Zhou2020: 20 per-subject zips S01-S20'),
    45: ('phaseC', 'Gao2026: 44 per-subject zips'),
    90: ('phaseC', 'Kara-One: Neuroscan .cnt + stimulus files, custom reader'),
    88: ('pending', 'ChineseEEG-2: NEMAR 403; NEW source scidb.cn to probe'),
    73: ('pending', 'SADT: wrong figshare ID; NEW source figshare 14273687 (dataset.mat) to probe'),
    1:  ('pending', 'HBN: user-HELD'),
    85: ('pending', 'ds004718 LePetitPrince: partial 1980win, mirror deleted per user - incomplete, needs redo'),
    128: ('pending', 'ds005280 Laser pain: HELD per user'),
    46: ('pending', 'ds007221 Cross-Env MI: HELD per user'),
    89: ('pending', 'ds005170 Chisco: HELD per user'),
    87: ('pending', 'ds004952 ChineseEEG: HELD per user'),
    69: ('in_pipeline', 'ds004621 Nencki: PAUSED per user (SIGSTOP)'),
}
C.update(UPDATES)

ALL_ROWS = sorted(set(by_row) | {3, 6, 7, 17, 33, 62, 66})  # 74 direct + 7 registration = 81
TABLE_GB = {r['row']: r['size_gb'] for r in rows}
TABLE_GB.update({3: 54.81, 6: 27, 7: 30, 17: 0, 33: 1.12, 62: 31.4, 66: 2})

cats = {}
for row in ALL_ROWS:
    cat, note = C.get(row, ('pending', ''))
    cats.setdefault(cat, []).append(row)

print('=== row counts by category (total %d rows) ===' % len(ALL_ROWS))
for cat in ('done', 'done_presession', 'in_pipeline', 'heldout', 'ineligible',
            'unreachable', 'phaseC', 'registration', 'pending'):
    rs = cats.get(cat, [])
    gb = sum(TABLE_GB.get(r, 0) for r in rs)
    print('%-16s %2d rows  %8.1f GB(table)  rows=%s' % (cat, len(rs), gb, rs))

done = len(cats.get('done', []))
pre = len(cats.get('done_presession', []))
pipe = len(cats.get('in_pipeline', []))
total = len(ALL_ROWS)
print('\n=== percentages (row-count basis, total=%d) ===' % total)
print('done this session:        %2d/%d = %.1f%%' % (done, total, 100*done/total))
print('done incl pre-session:   %2d/%d = %.1f%%' % (done+pre, total, 100*(done+pre)/total))
print('done + in pipeline:      %2d/%d = %.1f%%' % (done+pre+pipe, total, 100*(done+pre+pipe)/total))

# actionable scope = total minus heldout/ineligible/unreachable/phaseC/registration
skip = sum(len(cats.get(c, [])) for c in ('heldout', 'ineligible', 'unreachable', 'phaseC', 'registration'))
actionable = total - skip
print('\n=== actionable scope (excl. heldout/ineligible/unreachable/phaseC/registration) ===')
print('actionable rows: %d (excluded %d)' % (actionable, skip))
print('done/actionable:            %2d/%d = %.1f%%' % (done+pre, actionable, 100*(done+pre)/actionable))
print('(done+pipeline)/actionable: %2d/%d = %.1f%%' % (done+pre+pipe, actionable, 100*(done+pre+pipe)/actionable))

# GB-weighted (table sizes; HBN 1770GB dominates)
tot_gb = sum(TABLE_GB.get(r, 0) for r in ALL_ROWS)
done_gb = sum(TABLE_GB.get(r, 0) for r in cats.get('done', []) + cats.get('done_presession', []))
pipe_gb = sum(TABLE_GB.get(r, 0) for r in cats.get('in_pipeline', []))
print('\n=== GB-weighted (table sizes, total %.0f GB) ===' % tot_gb)
print('done: %.0f GB = %.1f%%' % (done_gb, 100*done_gb/tot_gb))
print('done+pipeline: %.0f GB = %.1f%%' % (done_gb+pipe_gb, 100*(done_gb+pipe_gb)/tot_gb))
print('\npending rows:', cats.get('pending', []))
