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

# Two-branch variant: Swin + ConvNeXt + metadata only
FUSION_BRANCHES_OVERRIDE = ['swin', 'convnext']

# ── Main experiment: full fusion, 3 seeds; standalone + late-fusion baselines ─
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'serif',
                     'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
                     'font.size': 10, 'savefig.dpi': 300})

# Final model: EfficientNet dropped (ablation: macro-F1 0.8182 without it vs 0.8023 with it, 3 seeds).
# For the 5-backbone run use ['swin', 'convnext', 'efficientnet', 'densenet', 'resnet'].
FUSION_BRANCHES = globals().get('FUSION_BRANCHES_OVERRIDE', ['swin', 'convnext', 'densenet', 'resnet'])
BRANCH_ORDER = FUSION_BRANCHES   # only these feature files are loaded / required as inputs
NB = len(FUSION_BRANCHES)
print('fusion branches:', FUSION_BRANCHES)
data = load_fusion_data()
SEEDS = [42] if SMOKE else [42, 43, 44]
runs, rows = {}, []
for sd in SEEDS:
    print(f'\n=== FULL FUSION ({NB} backbones + metadata), seed {sd} ===')
    r, state, probs = run_fusion(data, branches=FUSION_BRANCHES, seed=sd)
    runs[sd] = (r, state, probs)
    rows.append(flat_row(r, 'fusion'))
    print('  VAL ', short(r['val']))
    print('  TEST', short(r['test']))

main, main_state, main_probs = runs[42]
for sd, (_, st, _) in runs.items():          # every head, so the app can use the seed ensemble
    torch.save(st, os.path.join(OUT, f'v2_fusion_{NB}b_seed{sd}.pth'))
torch.save(main_state, os.path.join(OUT, 'v2_fusion_seed42.pth'))
save_json(main, 'v2_fusion_seed42_summary.json')

yt = data['test']['y'].cpu().numpy()
pred = main_probs['test'].argmax(1)
pd.DataFrame({'image_id': data['test']['ids'], 'true': [CLASS_NAMES[i] for i in yt],
              'pred': [CLASS_NAMES[i] for i in pred],
              **{f'p_{c}': main_probs['test'][:, i] for i, c in enumerate(CLASS_NAMES)}}
             ).to_csv(os.path.join(OUT, 'v2_fusion_seed42_test_predictions.csv'), index=False)
cm = np.array(main['test']['confusion_matrix'])
pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
    os.path.join(OUT, 'v2_fusion_seed42_test_confusion_matrix.csv'))

print('\n' + '=' * 70 + '\nMAIN RESULT: fusion seed 42, TEST set (evaluated once)\n' + '=' * 70)
print(classification_report(yt, pred, labels=range(7), target_names=CLASS_NAMES, digits=4,
                            zero_division=0))
print('Confusion matrix (rows = true, cols = predicted):')
print(pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_string())
print(f"\nselected epoch {main['best_epoch']} (stopped at {main['stopped_epoch']}), "
      f"fused dim {main['fused_dim']}")

# ── same test set: each backbone alone, and plain probability averaging ──
base = []
for b in BRANCH_ORDER:
    p = data['test']['probs'][b]
    base.append({'model': f'{b} (standalone)', **{k: v for k, v in
                 metrics_from_preds(yt, p.argmax(1), p).items() if not isinstance(v, (dict, list))}})
p_avg = np.mean([data['test']['probs'][b] for b in FUSION_BRANCHES], 0)
base.append({'model': f'late fusion: mean of {NB} backbone probabilities',
             **{k: v for k, v in metrics_from_preds(yt, p_avg.argmax(1), p_avg).items()
                if not isinstance(v, (dict, list))}})
fus = pd.DataFrame(rows)
cols = ['test_acc', 'test_macro_f1', 'test_weighted_f1', 'test_bal_acc', 'test_mel_recall',
        'test_macro_auc']
base.append({'model': f'feature fusion ({NB} backbones) + metadata (seed 42)',
             **{k: v for k, v in main['test'].items() if not isinstance(v, (dict, list))}})
cmp = pd.DataFrame(base)[['model', 'accuracy', 'macro_f1', 'weighted_f1', 'balanced_acc',
                          'mel_recall', 'macro_auc']]
cmp.to_csv(os.path.join(OUT, 'v2_test_comparison.csv'), index=False)
print('\nTEST comparison (same 2,025 images):')
print(cmp.to_string(index=False, float_format=lambda v: f'{v:.4f}'))

if len(SEEDS) > 1:
    print(f'\nFusion over seeds {SEEDS} (TEST, mean ± sd):')
    for c in cols + ['test_minority_f1']:
        print(f'  {c:18s} {fus[c].mean():.4f} ± {fus[c].std(ddof=1):.4f}')
fus.to_csv(os.path.join(OUT, 'v2_fusion_seeds.csv'), index=False)

# ── seed ensemble: average the heads' probabilities (val-free, nothing tuned) ──
if len(SEEDS) > 1:
    p_ens = np.mean([runs[s][2]['test'] for s in SEEDS], 0)
    m_ens = metrics_from_preds(yt, p_ens.argmax(1), p_ens)
    save_json(m_ens, f'v2_fusion_{NB}b_ensemble_summary.json')
    pd.DataFrame({'image_id': data['test']['ids'], 'true': [CLASS_NAMES[i] for i in yt],
                  'pred': [CLASS_NAMES[i] for i in p_ens.argmax(1)],
                  **{f'p_{c}': p_ens[:, i] for i, c in enumerate(CLASS_NAMES)}}
                 ).to_csv(os.path.join(OUT, f'v2_fusion_{NB}b_ensemble_test_predictions.csv'), index=False)
    cm_ens = pd.DataFrame(np.array(m_ens['confusion_matrix']), index=CLASS_NAMES, columns=CLASS_NAMES)
    cm_ens.to_csv(os.path.join(OUT, f'v2_fusion_{NB}b_ensemble_test_confusion_matrix.csv'))
    print(f'\nSEED ENSEMBLE ({len(SEEDS)} heads), TEST: {short(m_ens)}')
    print(classification_report(yt, p_ens.argmax(1), labels=range(7), target_names=CLASS_NAMES,
                                digits=4, zero_division=0))
    print(cm_ens.to_string())

# ── figures for the paper ──
names = [c.upper() for c in CLASS_NAMES]
row_norm = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(3.4, 3.1))
ax.imshow(row_norm, cmap='Blues', vmin=0, vmax=1)
for i in range(7):
    for j in range(7):
        ax.text(j, i, cm[i, j], ha='center', va='center', fontsize=7,
                color='white' if row_norm[i, j] > 0.6 else 'black')
ax.set_xticks(range(7)); ax.set_xticklabels(names, rotation=45, ha='right', fontsize=7)
ax.set_yticks(range(7)); ax.set_yticklabels(names, fontsize=7)
ax.set_xlabel('Predicted class'); ax.set_ylabel('True class')
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig_confusion_matrix_test.png')); plt.close(fig)

f1_fusion = [main['test']['report'][c]['f1-score'] for c in CLASS_NAMES]
best_single = max(BRANCH_ORDER, key=lambda b: metrics_from_preds(
    yt, data['test']['probs'][b].argmax(1))['macro_f1'])
f1_single = f1_score(yt, data['test']['probs'][best_single].argmax(1), average=None,
                     labels=range(7), zero_division=0)
x = np.arange(7); wdt = 0.38
fig, ax = plt.subplots(figsize=(3.4, 2.4))
ax.bar(x - wdt / 2, f1_single, wdt, label=f'{best_single} alone', color='#9db4d3')
ax.bar(x + wdt / 2, f1_fusion, wdt, label='Feature fusion', color='#2f5d95')
for xi, v in zip(x + wdt / 2, f1_fusion):
    ax.text(xi, v + 0.015, f'{v:.2f}', ha='center', va='bottom', fontsize=6)
ax.set_xticks(x); ax.set_xticklabels(names, fontsize=7)
ax.set_ylim(0, 1.12); ax.set_ylabel('F1 score (test)')
ax.legend(fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig_per_class_f1_test.png')); plt.close(fig)
print('\nSaved fig_confusion_matrix_test.png and fig_per_class_f1_test.png')
