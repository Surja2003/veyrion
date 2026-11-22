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

# ── Ablations: branch removal, single branch, sampler/loss, metadata; 3 seeds ─
data = load_fusion_data()
SEEDS = [42] if SMOKE else [42, 43, 44]
ALL = BRANCH_ORDER
CONFIGS = [('A0 full model', {})]
CONFIGS += [(f'A- without {b}', {'branches': [x for x in ALL if x != b]}) for b in ALL]
CONFIGS += [(f'S- {b} only + metadata', {'branches': [b]}) for b in ALL]
CONFIGS += [('B1 random sampler + CE', {'sampler': 'random', 'loss': 'ce'}),
            ('B2 effective sampler + CE', {'sampler': 'effective', 'loss': 'ce'}),
            ('B3 random sampler + focal', {'sampler': 'random', 'loss': 'focal'}),
            ('C1 no metadata (images only)', {'use_meta': False})]
print(f'{len(CONFIGS)} configurations x {len(SEEDS)} seeds = {len(CONFIGS) * len(SEEDS)} runs')
print('A0 = effective sampler + focal loss + metadata + all 5 backbones (also serves as B4/C2).')

rows = []
t0 = time.time()
for name, kw in CONFIGS:
    for sd in SEEDS:
        r, _, _ = run_fusion(data, seed=sd, verbose=False, **kw)
        rows.append(flat_row(r, name))
        print(f"{name:34s} seed {sd} | ep {r['best_epoch']:2d} | TEST acc {r['test']['accuracy']*100:.2f} "
              f"macroF1 {r['test']['macro_f1']:.4f} | VAL macroF1 {r['val']['macro_f1']:.4f} "
              f"| {time.time() - t0:.0f}s")

runs = pd.DataFrame(rows)
runs.to_csv(os.path.join(OUT, 'v2_ablation_runs.csv'), index=False)
cols = ['test_acc', 'test_macro_f1', 'test_weighted_f1', 'test_mel_recall', 'test_minority_f1',
        'test_macro_auc', 'val_macro_f1']
m, s = mean_sd(runs, cols)
summary = m.copy()
for c in cols:
    summary[c + '_sd'] = s[c]
summary['delta_macro_f1_vs_A0'] = m['test_macro_f1'] - m.loc['A0 full model', 'test_macro_f1']
summary.to_csv(os.path.join(OUT, 'v2_ablation_summary.csv'))

print('\n' + '=' * 96 + f'\nABLATION SUMMARY — TEST set, mean ± sd over seeds {SEEDS}\n' + '=' * 96)
print(f"{'configuration':34s} {'accuracy %':>14s} {'macro-F1':>16s} {'MEL recall':>16s} "
      f"{'minority F1':>16s} {'dF1 vs A0':>10s}")
for name in m.index:
    def ms(c, k=1):
        return f'{m.loc[name, c] * k:.2f} ± {s.loc[name, c] * k:.2f}' if k != 1 else \
               f'{m.loc[name, c]:.4f} ± {s.loc[name, c]:.4f}'
    print(f'{name:34s} {ms("test_acc", 100):>14s} {ms("test_macro_f1"):>16s} '
          f'{ms("test_mel_recall"):>16s} {ms("test_minority_f1"):>16s} '
          f'{summary.loc[name, "delta_macro_f1_vs_A0"]:>+10.4f}')
print('\nminority F1 = mean F1 of AKIEC, VASC and DF. Checkpoints were selected on val_v2 only.')
