"""Build the Kaggle notebooks in notebooks/ from the code in src/.

    python build_notebooks.py            -> notebooks/*.ipynb
    python build_notebooks.py --scripts DIR  -> also DIR/*.py (same code, one script per notebook)
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'src')


def src(name):
    with open(os.path.join(SRC, name), encoding='utf-8') as f:
        return f.read().strip() + '\n'


SETTINGS = ('**Kaggle settings:** Accelerator = GPU T4 x2 (one GPU is used), Internet = On '
            '(ImageNet weights download), Persistence off. Run with *Save Version → Save & Run All*.')
BACKBONE_NOTES = {
    'efficientnet': 'EfficientNet-B4: blocks 5–8 + head trained, BatchNorm frozen, effective-number sampler, plain CE, 30 epochs.',
    'densenet': 'DenseNet-201: denseblock3, transition3, denseblock4 + head trained, BatchNorm frozen, effective-number sampler, plain CE, 30 epochs.',
    'resnet': 'Multi-scale ResNet-34 (layer1–3 pooled, 448-d): layer-wise LR, label smoothing 0.1, RandAugment, 20 epochs. BatchNorm trains; EMA copies its running statistics.',
    'swin': 'Swin-Tiny: AdamW 5e-5 trunk / 5e-4 head, label smoothing 0.1, RandAugment, 20 epochs.',
    'convnext': 'ConvNeXt-Base: layer-wise LR 1e-5 → 8e-5, head 5e-4, label smoothing 0.1, RandAugment, 20 epochs.',
}
FIXES = ('**What changed vs. the first runs:** EMA now has a warm-up and copies BatchNorm buffers '
         '(the old EMA kept ~47% of the random initial head for EfficientNet/DenseNet); model selection '
         'uses `val_v2` macro-F1, never the test set; features for train/val/test are extracted with the '
         'deterministic eval transform and saved with an `image_id` manifest; the test set is evaluated once.')

NOTEBOOKS = [
    ('00_split_v2', 'Phase 0 v2 — lesion-disjoint train / val / test',
     ['HAM10000 dataset (kmader/skin-cancer-mnist-ham10000) is not needed here.',
      'Attach **only** the output of `notebook2b05da16f1` (it holds `splits/train_split.csv` and `splits/val_split.csv`).'],
     'CPU is enough. ~1 minute.',
     ['train_v2.csv, val_v2.csv, test_v2.csv, split_v2_class_counts.csv, split_v2_stats.json'],
     ['common.py', 'split_v2.py'], None),
]
for i, b in enumerate(['efficientnet', 'densenet', 'resnet', 'swin', 'convnext'], start=1):
    NOTEBOOKS.append((
        f'0{i}_backbone_{b}_v2', f'Backbone fine-tuning v2 — {b}',
        ['Dataset **Skin Cancer MNIST: HAM10000** (kmader/skin-cancer-mnist-ham10000).',
         'Output of **00_split_v2** (train_v2.csv, val_v2.csv, test_v2.csv).',
         'Nothing else (old notebooks attached as inputs are harmless but unnecessary).'],
        SETTINGS + '\n\n' + BACKBONE_NOTES[b],
        [f'v2_{b}_{{train,val,test}}.npy (features), v2_{b}_{{split}}_probs.npy, v2_{b}_{{split}}_ids.csv',
         f'v2_{b}_best.pth, v2_{b}_history.csv, v2_{b}_summary.json (val + test report)'],
        ['common.py', 'backbone_train.py', 'backbones.py'],
        f"SPEC = BACKBONES['{b}']()\nsummary = run_backbone(SPEC, seed=42)"))
NOTEBOOKS += [
    ('06_fusion_v2', 'Main experiment — feature fusion + metadata (3 seeds) and baselines',
     ['Outputs of **00_split_v2** and all five backbone notebooks **01–05**.'],
     SETTINGS + '\n\nRuns in a few minutes: the backbones are not re-run, only the fusion head on cached features. '
     'MixUp is off. Focal loss is the standard one (γ = 2).',
     ['v2_fusion_seed42_summary.json, v2_fusion_seed42_test_predictions.csv, v2_fusion_seed42_test_confusion_matrix.csv',
      'v2_test_comparison.csv (each backbone alone, probability averaging, fusion), v2_fusion_seeds.csv',
      'fig_confusion_matrix_test.png, fig_per_class_f1_test.png, v2_fusion_seed42.pth'],
     ['common.py', 'fusion_core.py', 'run_fusion_main.py'], None),
    ('07_ablation_v2', 'Ablations — branch removal, single branch, sampler/loss, metadata (3 seeds)',
     ['Same inputs as **06_fusion_v2**.'],
     SETTINGS + '\n\n15 configurations × 3 seeds = 45 short runs (about an hour on a T4).',
     ['v2_ablation_runs.csv (every run), v2_ablation_summary.csv (mean ± sd, Δ vs A0)'],
     ['common.py', 'fusion_core.py', 'run_ablation.py'], None),
    ('09_tuning_v3', 'Post-hoc tuning — seed ensemble, val-tuned class biases, referral operating points',
     ['Outputs of **00_split_v2** and backbone notebooks **02 (DenseNet), 03 (ResNet), 04 (Swin), 05 (ConvNeXt)**. '
      'EfficientNet (01) is not needed.'],
     SETTINGS + '\n\nA few minutes: three 4-backbone fusion heads are retrained on cached features (same seeds as '
     '08_fusion_v3), then every bias / threshold is chosen on `val_v2` and applied once to the test set.',
     ['v3_tuning_runs.csv, v3_tuning_summary.csv, v3_tuned_biases.json',
      'v3_cm_D.csv, v3_cm_E.csv (test confusion matrices), v3_triage.csv (malignant-vs-benign referral)'],
     ['common.py', 'fusion_core.py', 'run_tuning.py'], None),
]
for slug, pair in [('10a_tta_convnext_resnet_v3', ['convnext', 'resnet']),
                   ('10b_tta_swin_densenet_v3', ['swin', 'densenet'])]:
    NOTEBOOKS.append((
        slug, f'Test-time augmentation — features for {pair[0]} and {pair[1]} (8 dihedral views)',
        ['Dataset **Skin Cancer MNIST: HAM10000** (kmader/skin-cancer-mnist-ham10000).',
         'Output of **00_split_v2**.',
         'Outputs of the two backbone notebooks: ' + ' and '.join(f'**{b}**' for b in pair) +
         ' (they hold `v2_<name>_best.pth`).'],
        SETTINGS + '\n\nNo training: the saved best checkpoints are loaded and every image is passed '
        'through 4 rotations × optional horizontal flip; features and probabilities are averaged. '
        'Run 10a and 10b at the same time (one per GPU slot).',
        [f'{{tta1,tta4,tta8}}_{b}_{{train,val,test}}.npy, _probs.npy, _ids.csv' for b in pair],
        ['common.py', 'backbone_train.py', 'backbones.py', 'tta_extract.py'],
        '\n'.join(f"run_tta('{b}')" for b in pair)))
NOTEBOOKS.append((
    '11_fusion_tta_v3', 'Fusion + post-hoc tuning on the TTA features',
    ['Outputs of **00_split_v2**, **10a** and **10b**. No backbone notebooks needed.'],
    SETTINGS + '\n\nSame code as 09_tuning_v3, only the feature files differ (per backbone, the TTA view set with the best val macro-F1), '
    'so the two notebooks are directly comparable.',
    ['v3_tuning_runs.csv, v3_tuning_summary.csv, v3_tuned_biases.json, v3_cm_D.csv, v3_cm_E.csv, v3_triage.csv'],
    ['common.py', 'fusion_core.py', 'use_tta_features.py', 'run_tuning.py'], None))


NOTEBOOKS.append((
    '12_fusion_swin_convnext_v3', 'Two-branch fusion — Swin + ConvNeXt + metadata, with the same post-hoc tuning',
    ['Outputs of **00_split_v2**, **04_backbone_swin_v2** and **05_backbone_convnext_v2**.'],
    SETTINGS + '\n\nSame code as 09_tuning_v3 with only two image branches, so the rows are directly comparable.',
    ['v3_tuning_runs.csv, v3_tuning_summary.csv, v3_tuned_biases.json, v3_cm_D.csv, v3_cm_E.csv, v3_triage.csv'],
    ['common.py', 'fusion_core.py', 'use_swin_convnext.py', 'run_tuning.py'], None))


NOTEBOOKS.append((
    '13_robustness_v3', 'Robustness to phone-like degradation — 4-backbone vs 2-backbone fusion',
    ['Dataset **Skin Cancer MNIST: HAM10000** (kmader/skin-cancer-mnist-ham10000).',
     'Outputs of **00_split_v2** and **02 (DenseNet), 03 (ResNet), 04 (Swin), 05 (ConvNeXt)** '
     '(they hold the features and `v2_<name>_best.pth`).'],
    SETTINGS + '\n\nTest images only are degraded (blur, JPEG, low resolution, noise, dim warm light; '
    'mild and severe). Fusion heads and referral thresholds come from clean train/val. About 30-40 minutes.',
    ['v3_robustness.csv (every condition x model), v3_robustness_drop.csv (average drop vs clean)'],
    ['common.py', 'backbone_train.py', 'backbones.py', 'fusion_core.py', 'run_robustness.py'], None))


NOTEBOOKS.append((
    '14_fusion_main_2backbone_v3', 'Main result — 2-backbone fusion (Swin + ConvNeXt + metadata), 3 seeds, figures, checkpoints',
    ['Outputs of **00_split_v2**, **04_backbone_swin_v2** and **05_backbone_convnext_v2**.'],
    SETTINGS + '\n\nSame code as 08_fusion_v3 with two image branches. Also saves every seed head and the seed-ensemble report.',
    ['v2_fusion_2b_seed{42,43,44}.pth, v2_fusion_2b_ensemble_summary.json, _test_predictions.csv, _test_confusion_matrix.csv',
     'v2_fusion_seed42_summary.json, v2_test_comparison.csv, v2_fusion_seeds.csv',
     'fig_confusion_matrix_test.png, fig_per_class_f1_test.png'],
    ['common.py', 'fusion_core.py', 'use_swin_convnext.py', 'run_fusion_main.py'], None))

NOTEBOOKS.append((
    '15_complexity_v3', 'Complexity, latency and hyper-parameters — no data needed',
    ['Nothing. No dataset and no notebook outputs are needed (weights stay random; size and speed do not depend on them).'],
    '**Kaggle settings:** Accelerator = GPU T4 x2 (for the GPU timing; CPU timings run on the same machine). '
    'Internet can stay off. About 5-10 minutes.',
    ['v3_hyperparams.csv (learning rates, epochs, schedule per model)',
     'v3_complexity.csv (params, size, GFLOPs, GPU / CPU-4-thread / CPU-1-thread latency, pipeline totals)'],
    ['common.py', 'backbone_train.py', 'backbones.py', 'fusion_core.py', 'run_complexity.py'], None))


NOTEBOOKS.append((
    '16_qualitative_v3', 'Qualitative results — example test images with the fusion model predictions',
    ['Dataset **Skin Cancer MNIST: HAM10000** (kmader/skin-cancer-mnist-ham10000).',
     'Output of the **final four-backbone fusion run** (08_fusion_v3; on Kaggle it was saved as 01_fusion_v3). '
     'It holds `v2_fusion_4b_ensemble_test_predictions.csv`.'],
    '**Kaggle settings:** Accelerator = None (CPU is enough), Internet off. About 1-2 minutes. '
    'No model is loaded: the figure uses the saved test predictions, and examples are chosen by a fixed rule.',
    ['fig_qualitative_correct.png (one typical correct test image per class)',
     'fig_qualitative_errors.png (the five most frequent confusions)', 'fig_qualitative_paper.png (column-width 2x3 version for the paper)',
     'qualitative_examples.csv, qualitative_summary.json'],
    ['run_qualitative.py'], None))


def md(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': text.splitlines(True)}


def code(text):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
            'source': text.rstrip('\n').splitlines(True)}


def build(script_dir=None):
    os.makedirs(os.path.join(HERE, 'notebooks'), exist_ok=True)
    if script_dir:
        os.makedirs(script_dir, exist_ok=True)
    for slug, title, inputs, settings, outputs, files, driver in NOTEBOOKS:
        intro = (f'# {title}\n\n**Attach as inputs:**\n' + ''.join(f'- {x}\n' for x in inputs) +
                 f'\n{settings}\n\n**Writes to /kaggle/working:**\n' + ''.join(f'- {x}\n' for x in outputs))
        if slug != '00_split_v2':
            intro += '\n' + FIXES + '\n'
        cells = [md(intro)] + [code(src(f)) for f in files]
        if driver:
            cells.append(code(driver))
        nb = {'cells': cells, 'nbformat': 4, 'nbformat_minor': 5,
              'metadata': {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
                           'language_info': {'name': 'python'}}}
        with open(os.path.join(HERE, 'notebooks', slug + '.ipynb'), 'w', encoding='utf-8') as f:
            json.dump(nb, f, indent=1, ensure_ascii=False)
        if script_dir:
            body = '\n\n'.join(''.join(c['source']) for c in cells if c['cell_type'] == 'code')
            with open(os.path.join(script_dir, slug + '.py'), 'w', encoding='utf-8') as f:
                f.write(body + '\n')
        print('built', slug)


if __name__ == '__main__':
    build(sys.argv[sys.argv.index('--scripts') + 1] if '--scripts' in sys.argv else None)
