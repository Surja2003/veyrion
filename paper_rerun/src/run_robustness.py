# ── Robustness to phone-like image degradation: 4-backbone vs 2-backbone fusion ──
# Fusion heads (3 seeds each) are trained on the CLEAN cached features exactly as before, and the
# referral thresholds are chosen on CLEAN val. Only the TEST images are degraded, then pushed
# through the saved backbone checkpoints and both fusion heads. Nothing is re-trained or re-tuned
# on degraded data. Decision rule fixed in advance: prefer the 4-backbone model only if it loses
# clearly less (>= 1pp macro-F1 on average, or clearly better malignant sensitivity); else 2.
import io
from PIL import ImageFilter, ImageEnhance

FOUR = ['swin', 'convnext', 'densenet', 'resnet']
TWO = ['swin', 'convnext']
MODELS = {'4-backbone': FOUR, '2-backbone': TWO}
SEEDS = [42] if SMOKE else [42, 43, 44]
MAL_IDX = [CLASS_NAMES.index(c) for c in ['mel', 'bcc', 'akiec']]

CONDITIONS = [('clean', None)] + [(k, lv) for k in ['blur', 'jpeg', 'lowres', 'noise', 'light']
                                  for lv in ['mild', 'severe']]
if SMOKE:
    CONDITIONS = CONDITIONS[:3]


def corrupt(img, kind, level, idx):
    if kind == 'clean':
        return img
    if kind == 'blur':                                  # out of focus / hand shake
        return img.filter(ImageFilter.GaussianBlur({'mild': 2, 'severe': 4}[level]))
    if kind == 'jpeg':                                  # messaging-app / low-storage compression
        buf = io.BytesIO()
        img.save(buf, 'JPEG', quality={'mild': 50, 'severe': 20}[level])
        buf.seek(0)
        return Image.open(buf).convert('RGB')
    if kind == 'lowres':                                # low-resolution camera / taken from far
        w, h = img.size
        f = {'mild': 3, 'severe': 6}[level]
        return img.resize((w // f, h // f), Image.BILINEAR).resize((w, h), Image.BILINEAR)
    if kind == 'noise':                                 # low light / cheap sensor
        a = np.asarray(img, np.float32)
        a = a + np.random.default_rng(idx).normal(0, {'mild': 10, 'severe': 25}[level], a.shape)
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if kind == 'light':                                 # dim indoor bulb: darker, flatter, warmer
        b, c, r, bl = {'mild': (0.75, 0.85, 1.08, 0.90), 'severe': (0.55, 0.70, 1.18, 0.78)}[level]
        img = ImageEnhance.Contrast(ImageEnhance.Brightness(img).enhance(b)).enhance(c)
        a = np.asarray(img, np.float32).copy()
        a[..., 0] *= r; a[..., 2] *= bl
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    raise ValueError(kind)


class CorruptDS(ImageDS):
    def __init__(self, df, img_map, tf, kind, level):
        super().__init__(df, img_map, tf)
        self.kind, self.level = kind, level

    def __getitem__(self, i):
        img = Image.open(self.img_map[self.ids[i]]).convert('RGB')
        return self.tf(corrupt(img, self.kind, self.level, i)), self.y[i]


def cond_name(kind, level):
    return kind if level is None else f'{kind}-{level}'


# ── 1. fusion heads on clean features; referral thresholds on clean val ──
BRANCH_ORDER = FOUR
FEATURE_PREFIX = 'v2'
data = load_fusion_data()
yv, yt = data['val']['y'].cpu().numpy(), data['test']['y'].cpu().numpy()
dims = {b: data['train']['feats'][b].shape[1] for b in FOUR}
heads, thr = {}, {}
for name, br in MODELS.items():
    heads[name], pv = [], []
    for sd in SEEDS:
        r, state, probs = run_fusion(data, branches=br, seed=sd, verbose=False)
        h = FusionNet({b: dims[b] for b in br}).to(device)
        h.load_state_dict(state); h.eval()
        heads[name].append(h); pv.append(probs['val'])
    mv = np.mean(pv, 0)[:, MAL_IDX].sum(1)
    pos = np.isin(yv, MAL_IDX)
    thr[name] = {}
    for target in [0.90, 0.95]:
        thr[name][target] = next((float(t) for t in np.round(np.arange(0.99, 0.0, -0.005), 3)
                                  if (mv[pos] >= t).mean() >= target), 0.0)
    print(f'  {name}: {len(heads[name])} heads trained | referral thresholds from clean val: {thr[name]}')

# ── 2. degraded test features from the saved backbone checkpoints ──
dfs = load_split_csvs()
img_map = build_image_map()
test_feats = {cond_name(k, lv): {} for k, lv in CONDITIONS}
for b in FOUR:
    spec = BACKBONES[b]()
    model = spec['build']().to(device)
    model.load_state_dict(torch.load(find_one(f'v2_{b}_best.pth'), map_location=device))
    t0 = time.time()
    for kind, level in CONDITIONS:
        loader = DataLoader(CorruptDS(dfs['test'], img_map, spec['eval_tf'], kind, level), 32,
                            shuffle=False, num_workers=WORKERS, pin_memory=True)
        _, ys, feats = predict(model, spec, loader, want_feats=True)
        assert (ys == yt).all()
        test_feats[cond_name(kind, level)][b] = torch.tensor(feats, dtype=torch.float32, device=device)
        if kind == 'clean':     # must reproduce the cached v2 test features
            diff = (test_feats['clean'][b] - data['test']['feats'][b]).abs().max().item()
            print(f'  {b}: clean test features vs cached v2: max |diff| {diff:.4f}')
    print(f'  {b}: {len(CONDITIONS)} conditions extracted ({time.time() - t0:.0f}s)')
    del model; gc.collect(); torch.cuda.empty_cache()

# ── 3. evaluate both models under every condition ──
rows = []
for kind, level in CONDITIONS:
    cn = cond_name(kind, level)
    split = dict(data['test']); split['feats'] = test_feats[cn]
    for name, br in MODELS.items():
        p = np.mean([fusion_probs(h, split, br) for h in heads[name]], 0)
        m = metrics_from_preds(yt, p.argmax(1), p)
        mal = p[:, MAL_IDX].sum(1); pos = np.isin(yt, MAL_IDX)
        row = {'condition': cn, 'model': name, 'accuracy': m['accuracy'], 'macro_f1': m['macro_f1'],
               'mel_recall': m['mel_recall'], 'mal_auc': roc_auc_score(pos, mal)}
        for target in [0.90, 0.95]:
            flag = mal >= thr[name][target]
            row[f'sens@{target:.2f}'] = flag[pos].mean()
            row[f'spec@{target:.2f}'] = (~flag[~pos]).mean()
        rows.append(row)

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, 'v3_robustness.csv'), index=False)
show = ['accuracy', 'macro_f1', 'mel_recall', 'mal_auc', 'sens@0.95', 'spec@0.95']
print('\n' + '=' * 110)
print('TEST under phone-like degradation (seed ensemble of 3 heads; thresholds from CLEAN val)')
print('=' * 110)
wide = res.pivot(index='condition', columns='model', values=show)
wide = wide.reindex([cond_name(k, lv) for k, lv in CONDITIONS])
print(wide.to_string(float_format=lambda v: f'{v:.4f}'))

print('\nAverage drop vs clean over all degraded conditions (negative = worse):')
clean = res[res.condition == 'clean'].set_index('model')[show]
deg = res[res.condition != 'clean'].groupby('model')[show].mean()
drop = (deg - clean).round(4)
print(drop.to_string())
drop.to_csv(os.path.join(OUT, 'v3_robustness_drop.csv'))

d4, d2 = drop.loc['4-backbone'], drop.loc['2-backbone']
gain_f1 = d4['macro_f1'] - d2['macro_f1']
gain_sens = d4['sens@0.95'] - d2['sens@0.95']
print(f'\n4-backbone minus 2-backbone (average degraded drop): macro-F1 {gain_f1:+.4f}, '
      f'malignant sensitivity@0.95 {gain_sens:+.4f}')
choice = '4-backbone' if (gain_f1 >= 0.01 or gain_sens >= 0.02) else '2-backbone'
print(f'Pre-registered rule -> choose {choice}')
