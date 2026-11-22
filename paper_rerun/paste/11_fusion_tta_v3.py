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

# ── Feature-level fusion of the five cached backbones + patient metadata ─────
BRANCH_ORDER = ['swin', 'convnext', 'efficientnet', 'densenet', 'resnet']
LOC_MAP = {'unknown': 0, 'abdomen': 1, 'acral': 2, 'back': 3, 'chest': 4, 'ear': 5, 'face': 6,
           'foot': 7, 'genital': 8, 'hand': 9, 'lower extremity': 10, 'neck': 11, 'scalp': 12,
           'trunk': 13, 'upper extremity': 14}
SEX_MAP = {'unknown': 0, 'male': 1, 'female': 2}
FUSION_BATCH = 128
FEATURE_PREFIX = 'v2'   # or 'tta1'/'tta4'/'tta8', or a dict {branch: prefix} (10a/10b TTA features)


def _prefix(b):
    return FEATURE_PREFIX[b] if isinstance(FEATURE_PREFIX, dict) else FEATURE_PREFIX
FUSION_EPOCHS = 3 if SMOKE else 60
FUSION_PATIENCE = 2 if SMOKE else 15


def load_fusion_data():
    """Load cached features for all branches/splits and check row order against the CSVs."""
    dfs = load_split_csvs()
    data = {}
    for s in SPLITS:
        d = dfs[s]
        feats, probs = {}, {}
        for b in BRANCH_ORDER:
            ids = pd.read_csv(find_one(f'{_prefix(b)}_{b}_{s}_ids.csv'))
            assert len(ids) == len(d) and (ids['image_id'].values == d['image_id'].values).all(), \
                f'{b}/{s}: feature rows are not in the same order as {s}_v2.csv'
            feats[b] = torch.tensor(np.load(find_one(f'{_prefix(b)}_{b}_{s}.npy')), dtype=torch.float32)
            probs[b] = np.load(find_one(f'{_prefix(b)}_{b}_{s}_probs.npy'))
        loc = d['localization'].fillna('unknown').str.lower().map(LOC_MAP).fillna(0).astype(int)
        sex = d['sex'].fillna('unknown').str.lower().map(SEX_MAP).fillna(0).astype(int)
        data[s] = {
            'feats': {b: v.to(device) for b, v in feats.items()},
            'probs': probs,
            'loc': torch.tensor(loc.values, device=device),
            'sex': torch.tensor(sex.values, device=device),
            'age': torch.tensor(d['age_z'].fillna(0.0).values, dtype=torch.float32, device=device),
            'y': torch.tensor(d['label'].values, device=device),
            'ids': d['image_id'].values,
        }
    dims = {b: data['train']['feats'][b].shape[1] for b in BRANCH_ORDER}
    print(f'  feature dims ({FEATURE_PREFIX}):', dims)
    return data


class FusionNet(nn.Module):
    def __init__(self, dims, use_meta=True):
        super().__init__()
        self.branches = list(dims)
        self.norms = nn.ModuleDict({b: nn.LayerNorm(d) for b, d in dims.items()})
        self.proj = nn.ModuleDict()
        width = 0
        for b, d in dims.items():
            if b == 'resnet':                 # 448 -> 128 bottleneck, as in the paper
                self.proj[b] = nn.Sequential(nn.Linear(d, 128), nn.Tanh(), nn.Dropout(0.3))
                width += 128
            else:
                width += d
        self.use_meta = use_meta
        if use_meta:
            self.loc_emb, self.sex_emb = nn.Embedding(15, 16), nn.Embedding(3, 8)
            self.meta_mlp = nn.Sequential(nn.Linear(16 + 8 + 1, 128), nn.GELU(), nn.LayerNorm(128))
            width += 128
        self.in_dim = width
        self.head = nn.Sequential(
            nn.Linear(width, 1024), nn.LayerNorm(1024), nn.GELU(), nn.Dropout(0.4),
            nn.Linear(1024, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(256, 7))

    def forward(self, feats, loc, sex, age):
        parts = []
        for b in self.branches:
            z = self.norms[b](feats[b])
            parts.append(self.proj[b](z) if b in self.proj else z)
        if self.use_meta:
            parts.append(self.meta_mlp(torch.cat([self.loc_emb(loc), self.sex_emb(sex),
                                                  age.unsqueeze(1)], 1)))
        return self.head(torch.cat(parts, 1))


def focal_loss(logits, y, gamma=2.0):
    """Standard multiclass focal loss (Lin et al., 2017), gamma = 2."""
    ce = F.cross_entropy(logits, y, reduction='none')
    return ((1 - torch.exp(-ce)) ** gamma * ce).mean()


@torch.no_grad()
def fusion_probs(model, split, branches):
    model.eval()
    logits = model({b: split['feats'][b] for b in branches}, split['loc'], split['sex'], split['age'])
    return torch.softmax(logits.float(), 1).cpu().numpy()


def run_fusion(data, branches=BRANCH_ORDER, use_meta=True, sampler='effective', loss='focal',
               seed=42, verbose=True):
    seed_everything(seed)
    branches = list(branches)
    dims = {b: data['train']['feats'][b].shape[1] for b in branches}
    model = FusionNet(dims, use_meta).to(device)
    ema = ModelEMA(model, decay=0.999)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=FUSION_EPOCHS, eta_min=1e-6)
    loss_fn = focal_loss if loss == 'focal' else F.cross_entropy

    tr = data['train']
    y_np = tr['y'].cpu().numpy()
    n = len(y_np)
    steps = max(1, n // FUSION_BATCH)
    gen = torch.Generator().manual_seed(seed)
    w = torch.tensor(effective_number_weights(y_np)[y_np], dtype=torch.double)

    best_f1, best_epoch, best_state, bad = -1.0, 0, None, 0
    for epoch in range(1, FUSION_EPOCHS + 1):
        model.train()
        idx = (torch.multinomial(w, n, replacement=True, generator=gen) if sampler == 'effective'
               else torch.randperm(n, generator=gen)).to(device)
        tot = 0.0
        for k in range(steps):
            bi = idx[k * FUSION_BATCH:(k + 1) * FUSION_BATCH]
            logits = model({b: tr['feats'][b][bi] for b in branches},
                           tr['loc'][bi], tr['sex'][bi], tr['age'][bi])
            l = loss_fn(logits, tr['y'][bi])
            opt.zero_grad(set_to_none=True); l.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); ema.update(model)
            tot += l.item()
        sched.step()
        p = fusion_probs(ema.ema, data['val'], branches)
        f1 = f1_score(data['val']['y'].cpu().numpy(), p.argmax(1), average='macro', zero_division=0)
        mark = ''
        if f1 > best_f1:
            best_f1, best_epoch, bad, mark = f1, epoch, 0, ' *'
            best_state = {k: v.detach().clone() for k, v in ema.ema.state_dict().items()}
        else:
            bad += 1
        if verbose:
            print(f'  ep {epoch:02d} loss {tot / steps:.4f} val macroF1 {f1:.4f}{mark}')
        if bad >= FUSION_PATIENCE:
            break

    ema.ema.load_state_dict(best_state)
    out = {'branches': '+'.join(branches), 'use_meta': use_meta, 'sampler': sampler, 'loss': loss,
           'seed': seed, 'best_epoch': best_epoch, 'stopped_epoch': epoch, 'fused_dim': model.in_dim}
    probs = {}
    for s in ['val', 'test']:
        probs[s] = fusion_probs(ema.ema, data[s], branches)
        out[s] = metrics_from_preds(data[s]['y'].cpu().numpy(), probs[s].argmax(1), probs[s])
    return out, best_state, probs


def flat_row(r, name):
    """One table row: test metrics (and val macro-F1 for reference)."""
    t = r['test']
    return {'config': name, 'seed': r['seed'], 'best_epoch': r['best_epoch'],
            'test_acc': t['accuracy'], 'test_macro_f1': t['macro_f1'],
            'test_weighted_f1': t['weighted_f1'], 'test_bal_acc': t['balanced_acc'],
            'test_mel_recall': t['mel_recall'], 'test_minority_f1': t['minority_f1'],
            'test_macro_auc': t.get('macro_auc', np.nan), 'val_macro_f1': r['val']['macro_f1']}


def mean_sd(df, cols):
    g = df.groupby('config', sort=False)[cols]
    m, s = g.mean(), g.std(ddof=1).fillna(0.0)
    return m, s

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

# ── Post-hoc tuning on the 4-backbone fusion: seed ensemble + val-tuned class biases ──
# Nothing here looks at the test set until the very end: every bias / threshold is chosen on
# val_v2 only, then applied once to test. Fusion heads are retrained from the cached features
# (same seeds as 08_fusion_v3, so the single-seed rows reproduce that notebook).
FUSION_BRANCHES = globals().get('FUSION_BRANCHES_OVERRIDE', ['swin', 'convnext', 'densenet', 'resnet'])
BRANCH_ORDER = FUSION_BRANCHES
SEEDS = [42, 43] if SMOKE else [42, 43, 44]
MALIGNANT = ['mel', 'bcc', 'akiec']
MAL_IDX = [CLASS_NAMES.index(c) for c in MALIGNANT]
MEL = CLASS_NAMES.index('mel')
print('fusion branches:', FUSION_BRANCHES, '| seeds:', SEEDS, '| features:', FEATURE_PREFIX)

data = load_fusion_data()
yv = data['val']['y'].cpu().numpy()
yt = data['test']['y'].cpu().numpy()
train_prior = np.bincount(data['train']['y'].cpu().numpy(), minlength=7) / len(data['train']['y'])

P = {}                                   # seed -> {'val': probs, 'test': probs}
for sd in SEEDS:
    r, _, probs = run_fusion(data, branches=FUSION_BRANCHES, seed=sd, verbose=False)
    P[sd] = probs
    print(f'  seed {sd}: ep {r["best_epoch"]:2d} | VAL macroF1 {r["val"]["macro_f1"]:.4f} | '
          f'TEST {short(r["test"])}')


def macro_f1(y, p):
    return f1_score(y, p, average='macro', zero_division=0)


def apply_bias(probs, b):
    return (np.log(np.clip(probs, 1e-9, 1)) + b).argmax(1)


def fit_prior_tau(pv):
    """One parameter: logit adjustment log p - tau * log(train prior). Chosen on val."""
    best = (macro_f1(yv, pv.argmax(1)), 0.0)
    for tau in np.round(np.arange(0.0, 1.51, 0.05), 2):
        f = macro_f1(yv, apply_bias(pv, -tau * np.log(train_prior)))
        if f > best[0] + 1e-9:
            best = (f, float(tau))
    return best[1]


def fit_class_bias(pv, min_mel_recall=None, grid=np.round(np.arange(-2.0, 2.01, 0.1), 2), passes=3):
    """Six free biases (NV fixed at 0), coordinate ascent on val macro-F1.
    With min_mel_recall, candidates whose val MEL recall falls below it are rejected."""
    def score(b):
        pred = apply_bias(pv, b)
        if min_mel_recall is not None:
            rec = (pred[yv == MEL] == MEL).mean()
            if rec < min_mel_recall:
                return -1.0 + rec              # infeasible: push MEL recall up first
        return macro_f1(yv, pred)
    b = np.zeros(7)
    cur = score(b)
    for _ in range(passes):
        for c in range(1, 7):
            for v in grid:
                trial = b.copy(); trial[c] = v
                s = score(trial)
                if s > cur + 1e-9:
                    cur, b = s, trial
    return b


def mal_threshold(pv, target_sens):
    """Largest threshold on P(malignant) whose val sensitivity is still >= target."""
    mv = pv[:, MAL_IDX].sum(1)
    pos = np.isin(yv, MAL_IDX)
    for t in np.round(np.arange(0.99, 0.0, -0.005), 3):
        if (mv[pos] >= t).mean() >= target_sens:
            return float(t)
    return 0.0


def referral(flag, y, label, t):
    pos = np.isin(y, MAL_IDX)
    return {'operating_point': label, 'threshold': t, 'sensitivity': flag[pos].mean(),
            'specificity': (~flag[~pos]).mean(), 'referral_rate': flag.mean(),
            'malignant_missed': int((~flag[pos]).sum()), 'benign_referred': int(flag[~pos].sum())}


rows, cms = [], {}


def add(name, pred_t, probs_t, seed='ens'):
    m = metrics_from_preds(yt, pred_t, probs_t)
    cm = m['confusion_matrix']
    rows.append({'method': name, 'seed': seed, 'accuracy': m['accuracy'], 'macro_f1': m['macro_f1'],
                 'weighted_f1': m['weighted_f1'], 'balanced_acc': m['balanced_acc'],
                 'mel_recall': m['mel_recall'], 'mel_f1': m['report']['mel']['f1-score'],
                 'minority_f1': m['minority_f1'], 'mel_to_nv': cm[MEL][0], 'nv_to_mel': cm[0][MEL]})
    if seed == 'ens':
        cms[name] = m


# ── (1) single seeds: plain argmax and per-seed tuning (shows the spread) ──
for sd in SEEDS:
    pv, pt = P[sd]['val'], P[sd]['test']
    add('A single seed', pt.argmax(1), pt, sd)
    add('C single seed + prior adj.', apply_bias(pt, -fit_prior_tau(pv) * np.log(train_prior)), pt, sd)
    add('D single seed + class bias', apply_bias(pt, fit_class_bias(pv)), pt, sd)

# ── (2) seed ensemble, then the same tuning on the ensembled val probabilities ──
ev = np.mean([P[s]['val'] for s in SEEDS], 0)
et = np.mean([P[s]['test'] for s in SEEDS], 0)
add('B seed ensemble', et.argmax(1), et)
tau = fit_prior_tau(ev)
add('C seed ensemble + prior adj.', apply_bias(et, -tau * np.log(train_prior)), et)
b_f1 = fit_class_bias(ev)
add('D seed ensemble + class bias', apply_bias(et, b_f1), et)
b_mel = fit_class_bias(ev, min_mel_recall=0.80)
add('E seed ensemble + class bias (val MEL rec>=0.80)', apply_bias(et, b_mel), et)
biases = {'prior_tau': tau,
          'class_bias_macro_f1': dict(zip(CLASS_NAMES, b_f1.round(2).tolist())),
          'class_bias_mel_recall_0.80': dict(zip(CLASS_NAMES, b_mel.round(2).tolist()))}

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, 'v3_tuning_runs.csv'), index=False)
num = [c for c in res.columns if c not in ('method', 'seed')]
res.groupby('method', sort=False)[num].agg(['mean', 'std']).round(4).to_csv(
    os.path.join(OUT, 'v3_tuning_summary.csv'))
save_json(biases, 'v3_tuned_biases.json')

print('\n' + '=' * 108)
print('TEST — post-hoc tuning (every bias chosen on val_v2 only; single-seed rows = mean ± sd)')
print('=' * 108)
print(f'{"method":50s} {"acc %":>14s} {"macro-F1":>16s} {"MEL recall":>16s} {"MEL F1":>7s} '
      f'{"MEL→NV":>7s} {"NV→MEL":>7s}')
for meth, g in res.groupby('method', sort=False):
    def ms(c, k=1, d=4):
        return f'{g[c].mean()*k:.{d}f} ± {g[c].std(ddof=1)*k:.{d}f}' if len(g) > 1 else f'{g[c].mean()*k:.{d}f}'
    print(f'{meth:50s} {ms("accuracy", 100, 2):>14s} {ms("macro_f1"):>16s} {ms("mel_recall"):>16s} '
          f'{g["mel_f1"].mean():7.4f} {g["mel_to_nv"].mean():7.1f} {g["nv_to_mel"].mean():7.1f}')
print('\nTuned on val:', json.dumps(biases))

for name, b in [('D seed ensemble + class bias', b_f1),
                ('E seed ensemble + class bias (val MEL rec>=0.80)', b_mel)]:
    pred = apply_bias(et, b)
    print(f'\nTEST classification report — {name}:')
    print(classification_report(yt, pred, labels=range(7), target_names=CLASS_NAMES, digits=4,
                                zero_division=0))
    cm = pd.DataFrame(np.array(cms[name]['confusion_matrix']), index=CLASS_NAMES, columns=CLASS_NAMES)
    cm.to_csv(os.path.join(OUT, f'v3_cm_{name[0]}.csv'))
    print('Confusion matrix (rows = true, cols = predicted):')
    print(cm.to_string())

# ── (3) referral view: malignant (MEL+BCC+AKIEC) vs benign, thresholds chosen on val ──
pos_t = np.isin(yt, MAL_IDX)
mal_t = et[:, MAL_IDX].sum(1)
tri = [referral(np.isin(et.argmax(1), MAL_IDX), yt, 'argmax of 7 classes', 'argmax')]
for target in [0.90, 0.95]:
    t = mal_threshold(ev, target)
    tri.append(referral(mal_t >= t, yt, f'val sensitivity >= {target:.2f}', t))
tri = pd.DataFrame(tri)
tri['auc_malignant'] = roc_auc_score(pos_t, mal_t)
tri.to_csv(os.path.join(OUT, 'v3_triage.csv'), index=False)
print(f'\nReferral (malignant = MEL+BCC+AKIEC vs benign) on TEST — {pos_t.sum()} malignant, '
      f'{(~pos_t).sum()} benign; thresholds from val:')
print(tri.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
