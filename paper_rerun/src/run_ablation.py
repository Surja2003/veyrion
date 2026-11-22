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
