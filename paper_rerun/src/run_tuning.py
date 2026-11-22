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
