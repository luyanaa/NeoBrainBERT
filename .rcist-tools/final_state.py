import json
s = json.load(open('/root/NeoBERT/logs/rcist/STATIC/train/trainer_state.json'))
exp = s.get('exposure', {})
print('data_wait_seconds_total:', round(exp.get('data_wait_seconds', 0), 2))
de = exp.get('dataset_exposure', {})
tot = sum(v.get('valid_tokens', 0) for v in de.values())
print('total_valid_tokens_exposed:', tot)
print('datasets_tracked:', len(de))
print('epoch:', s.get('epoch'))
try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator('/root/NeoBERT/logs/rcist/STATIC/train/neobert-eeg', size_guidance={'scalars': 0})
    acc.Reload()
    ev = acc.Scalars('loss')
    print('loss first/last:', round(ev[0].value, 4), round(ev[-1].value, 4), 'n=', len(ev))
    er = acc.Scalars('repr_eff_rank') if 'repr_eff_rank' in acc.Tags()['scalars'] else None
    if er: print('eff_rank last:', round(er[-1].value, 1))
    sm = acc.Scalars('repr_std_min') if 'repr_std_min' in acc.Tags()['scalars'] else None
    if sm: print('std_min last:', round(sm[-1].value, 3))
except Exception as e:
    print('tb err', str(e)[:80])
