# ── Shared helpers: paths, seeding, EMA, metrics ─────────────────────────────
import os, gc, json, time, copy, random, glob
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (f1_score, accuracy_score, classification_report,
                             confusion_matrix, balanced_accuracy_score, roc_auc_score)

CLASS_NAMES = ['nv', 'mel', 'bkl', 'bcc', 'akiec', 'vasc', 'df']
MINORITY = ['akiec', 'vasc', 'df']          # three smallest classes
SPLITS = ['train', 'val', 'test']

IN_ROOT = os.environ.get('RERUN_INPUT', '/kaggle/input')
OUT = os.environ.get('RERUN_OUTPUT', '/kaggle/working')
SMOKE = os.environ.get('RERUN_SMOKE') == '1'   # tiny local test run, never set on Kaggle
os.makedirs(OUT, exist_ok=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_AMP = device.type == 'cuda'
print(f'device={device}  amp={USE_AMP}  input={IN_ROOT}  output={OUT}  smoke={SMOKE}')


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


def find_one(name, root=None):
    """Return the single file called `name` under the inputs. Refuse to guess."""
    root = root or IN_ROOT
    hits = sorted(set(glob.glob(os.path.join(root, '**', name), recursive=True)))
    if not hits:
        raise FileNotFoundError(f'{name} not found under {root}. Attach the notebook that produces it.')
    if len(hits) > 1:
        raise RuntimeError(f'{name} found {len(hits)} times:\n  ' + '\n  '.join(hits) +
                           '\nDetach the extra input so exactly one copy is attached.')
    return hits[0]


def load_split_csvs():
    dfs = {s: pd.read_csv(find_one(f'{s}_v2.csv')) for s in SPLITS}
    for s, d in dfs.items():
        print(f'  {s:5s}: {len(d):5d} images  <- {find_one(f"{s}_v2.csv")}')
    return dfs


class ModelEMA:
    """EMA of weights with warm-up; BatchNorm buffers are copied, not averaged.

    Warm-up: decay_t = min(decay, (1+t)/(10+t)), so early on the EMA follows the live
    model instead of staying anchored to the random initial head.
    """
    def __init__(self, model, decay=0.999):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay, self.updates = decay, 0

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = min(self.decay, (1 + self.updates) / (10 + self.updates))
        for e, m in zip(self.ema.parameters(), model.parameters()):
            e.mul_(d).add_(m.detach(), alpha=1 - d)
        for e, m in zip(self.ema.buffers(), model.buffers()):
            e.copy_(m)


def effective_number_weights(labels, beta=0.9999):
    """Class-balanced weights of Cui et al. (CVPR 2019), normalised to sum to 7."""
    counts = np.bincount(labels, minlength=7).astype(float)
    w = (1.0 - beta) / (1.0 - np.power(beta, counts))
    return w / w.sum() * 7


def metrics_from_preds(y_true, y_pred, probs=None):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    per_f1 = f1_score(y_true, y_pred, average=None, labels=range(7), zero_division=0)
    rep = classification_report(y_true, y_pred, labels=range(7), target_names=CLASS_NAMES,
                                digits=4, output_dict=True, zero_division=0)
    m = {
        'accuracy': accuracy_score(y_true, y_pred),
        'macro_f1': f1_score(y_true, y_pred, average='macro', zero_division=0),
        'weighted_f1': f1_score(y_true, y_pred, average='weighted', zero_division=0),
        'balanced_acc': balanced_accuracy_score(y_true, y_pred),
        'mel_recall': rep['mel']['recall'],
        'minority_f1': float(np.mean([per_f1[CLASS_NAMES.index(c)] for c in MINORITY])),
        'report': rep,
        'confusion_matrix': confusion_matrix(y_true, y_pred, labels=range(7)).tolist(),
    }
    if probs is not None and len(np.unique(y_true)) == 7:
        m['macro_auc'] = roc_auc_score(y_true, probs, multi_class='ovr', average='macro')
    return m


def short(m):
    s = (f"acc={m['accuracy']*100:.2f}%  macroF1={m['macro_f1']:.4f}  "
         f"wF1={m['weighted_f1']:.4f}  balAcc={m['balanced_acc']:.4f}  MELrec={m['mel_recall']:.4f}")
    if 'macro_auc' in m:
        s += f"  AUC={m['macro_auc']:.4f}"
    return s


def save_json(obj, name):
    path = os.path.join(OUT, name)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2, default=float)
    print(f'  saved {path}')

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
