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
