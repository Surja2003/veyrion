# ── Phase 0 v2: lesion-disjoint train / val / test ───────────────────────────
# The old 2,025-image validation set becomes the held-out TEST set (used once, at the end).
# A new validation set is carved out of the old 7,990-image training set by lesion_id.
from sklearn.model_selection import StratifiedGroupKFold

old_train = pd.read_csv(find_one('train_split.csv'))
old_val = pd.read_csv(find_one('val_split.csv'))
need = ['image_id', 'label', 'lesion_id', 'age', 'sex', 'localization']
for name, d in [('train_split.csv', old_train), ('val_split.csv', old_val)]:
    missing = [c for c in need if c not in d.columns]
    assert not missing, f'{name} is missing columns {missing}'
print(f'old train {len(old_train)} | old val (-> new TEST) {len(old_val)}')

y, g = old_train['label'].values, old_train['lesion_id'].values
p_all = np.bincount(y, minlength=7) / len(y)
best = None
for k, (tr_idx, va_idx) in enumerate(StratifiedGroupKFold(n_splits=6, shuffle=True,
                                                          random_state=42).split(old_train, y, g)):
    cnt = np.bincount(y[va_idx], minlength=7)
    score = np.abs(cnt / cnt.sum() - p_all).sum()
    ok = cnt.min() >= (1 if SMOKE else 10)
    print(f'  fold {k}: val={len(va_idx)} min class count={cnt.min()} L1 gap={score:.4f} {"ok" if ok else "rejected"}')
    if ok and (best is None or score < best[0]):
        best = (score, k, tr_idx, va_idx)
assert best is not None, 'no fold has every class in validation'
_, k, tr_idx, va_idx = best
print(f'selected fold {k}')

train_v2 = old_train.iloc[tr_idx].reset_index(drop=True)
val_v2 = old_train.iloc[va_idx].reset_index(drop=True)
test_v2 = old_val.reset_index(drop=True)

# lesion-level isolation between all three sets
L = {n: set(d['lesion_id']) for n, d in [('train', train_v2), ('val', val_v2), ('test', test_v2)]}
assert not (L['train'] & L['val']), 'lesion overlap train/val'
assert not (L['train'] & L['test']), 'lesion overlap train/test'
assert not (L['val'] & L['test']), 'lesion overlap val/test'
ids = pd.concat([train_v2['image_id'], val_v2['image_id'], test_v2['image_id']])
assert ids.is_unique, 'an image appears in two splits'
if not SMOKE:
    assert len(ids) == 10015, f'expected 10,015 images, got {len(ids)}'

# age z-score from the NEW training set only; missing age -> 0 (= training mean)
age_mean, age_std = train_v2['age'].mean(), train_v2['age'].std()
for d in (train_v2, val_v2, test_v2):
    d['age_z'] = ((d['age'] - age_mean) / age_std).fillna(0.0)

for name, d in [('train', train_v2), ('val', val_v2), ('test', test_v2)]:
    d.to_csv(os.path.join(OUT, f'{name}_v2.csv'), index=False)

table = pd.DataFrame({n: np.bincount(d['label'], minlength=7)
                      for n, d in [('train', train_v2), ('val', val_v2), ('test', test_v2)]},
                     index=[c.upper() for c in CLASS_NAMES])
table['total'] = table.sum(1)
table.loc['Total'] = table.sum(0)
print('\nClass counts per split (Table 1 of the paper):')
print(table.to_string())
table.to_csv(os.path.join(OUT, 'split_v2_class_counts.csv'))
save_json({'fold': int(k), 'n_splits': 6, 'random_state': 42,
           'age_mean_train_v2': float(age_mean), 'age_std_train_v2': float(age_std),
           'lesions': {n: len(v) for n, v in L.items()},
           'images': {'train': len(train_v2), 'val': len(val_v2), 'test': len(test_v2)}},
          'split_v2_stats.json')
print('\nDone. Outputs: train_v2.csv, val_v2.csv, test_v2.csv')
