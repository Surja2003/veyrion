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
