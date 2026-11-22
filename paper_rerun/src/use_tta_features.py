# ── Pick the TTA view set per backbone, on val_v2 only (standalone macro-F1) ──
_val = load_split_csvs()['val']['label'].values
FEATURE_PREFIX, _rows = {}, []
for _b in ['swin', 'convnext', 'densenet', 'resnet']:
    _scores = {}
    for _n in ['tta1', 'tta4', 'tta8']:
        _p = np.load(find_one(f'{_n}_{_b}_val_probs.npy'))
        _scores[_n] = f1_score(_val, _p.argmax(1), average='macro', zero_division=0)
    FEATURE_PREFIX[_b] = max(_scores, key=lambda n: (_scores[n], n == 'tta1'))   # ties -> no TTA
    _rows.append({'backbone': _b, **{k: round(v, 4) for k, v in _scores.items()},
                  'chosen': FEATURE_PREFIX[_b]})
print('Val macro-F1 per view set (backbone alone) — chosen set used for fusion:')
print(pd.DataFrame(_rows).to_string(index=False))
