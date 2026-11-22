"""Render excerpts of the Kaggle run logs as figures (proof of each run).
Every line below is copied from the logs of the notebooks on kaggle.com/nespendradas2003."""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
os.makedirs(OUT, exist_ok=True)

SPLIT = ['  train:  6651 images  <- /kaggle/input/notebooks/nespendradas2003/00-split-v2/train_v2.csv',
         '  val  :  1339 images  <- /kaggle/input/notebooks/nespendradas2003/00-split-v2/val_v2.csv',
         '  test :  2025 images  <- /kaggle/input/notebooks/nespendradas2003/00-split-v2/test_v2.csv']

LOGS = {
    'log_01_efficientnet.png': ('01_backbone_efficientnet_v2  |  Successfully ran in 3710.1s  |  GPU T4 x2', [
        'BACKBONE EFFICIENTNET | epochs=30 | img=448 | batch=16x4 | sampler=effective', *SPLIT,
        '  images found: 10015',
        '  train: features (6651, 1792) saved',
        '  val  : features (1339, 1792) saved',
        '  VAL   acc=84.47%  macroF1=0.7516  wF1=0.8479  balAcc=0.7436  MELrec=0.6813  AUC=0.9587',
        '  test : features (2025, 1792) saved',
        '  TEST  acc=82.62%  macroF1=0.7129  wF1=0.8299  balAcc=0.6886  MELrec=0.6849  AUC=0.9640']),
    'log_02_densenet.png': ('02_backbone_densenet_v2  |  Successfully ran in 4715.6s  |  GPU T4 x2', [
        'BACKBONE DENSENET | epochs=30 | img=448 | batch=16x4 | sampler=effective', *SPLIT,
        '  train: features (6651, 1920) saved',
        '  val  : features (1339, 1920) saved',
        '  VAL   acc=85.88%  macroF1=0.7734  wF1=0.8579  balAcc=0.7774  MELrec=0.6125  AUC=0.9727',
        '  test : features (2025, 1920) saved',
        '  TEST  acc=85.33%  macroF1=0.7622  wF1=0.8530  balAcc=0.7438  MELrec=0.6429  AUC=0.9589']),
    'log_03_resnet.png': ('03_backbone_resnet_v2  |  Successfully ran in 2630.3s  |  GPU T4 x2', [
        'BACKBONE RESNET | epochs=20 | img=448 | batch=16x4 | sampler=shuffle', *SPLIT,
        '  train: features (6651, 448) saved',
        '  val  : features (1339, 448) saved',
        '  VAL   acc=85.66%  macroF1=0.6634  wF1=0.8508  balAcc=0.6804  MELrec=0.6312  AUC=0.9564',
        '  test : features (2025, 448) saved',
        '  TEST  acc=85.73%  macroF1=0.6481  wF1=0.8501  balAcc=0.6534  MELrec=0.6218  AUC=0.9556']),
    'log_04_swin.png': ('04_backbone_swin_v2  |  Successfully ran in 3849.8s  |  GPU T4 x2', [
        'BACKBONE SWIN | epochs=20 | img=448 | batch=16x4 | sampler=shuffle', *SPLIT,
        '  train: features (6651, 768) saved',
        '  val  : features (1339, 768) saved',
        '  VAL   acc=89.25%  macroF1=0.7980  wF1=0.8910  balAcc=0.7934  MELrec=0.6937  AUC=0.9755',
        '  test : features (2025, 768) saved',
        '  TEST  acc=88.44%  macroF1=0.7954  wF1=0.8821  balAcc=0.7697  MELrec=0.6723  AUC=0.9626']),
    'log_05_convnext.png': ('05_backbone_convnext_v2  |  Successfully ran in 6462.8s  |  GPU T4 x2', [
        'BACKBONE CONVNEXT | epochs=20 | img=448 | batch=16x4 | sampler=shuffle',
        '  trainable params: 87,573,639 / 87,573,639',
        'Ep 01/20 | loss 1.3610 | EMA acc 0.6736 F1 0.1236 | LIVE acc 0.6744 F1 0.1273 | 337s  * best',
        'Ep 03/20 | loss 0.9305 | EMA acc 0.8297 F1 0.5426 | LIVE acc 0.8364 F1 0.5984 | 312s  * best',
        'Ep 07/20 | loss 0.7054 | EMA acc 0.8805 F1 0.7640 | LIVE acc 0.8835 F1 0.7936 | 312s  * best',
        'Ep 10/20 | loss 0.6410 | EMA acc 0.8925 F1 0.8026 | LIVE acc 0.8865 F1 0.8070 | 311s  * best',
        'Ep 13/20 | loss 0.6027 | EMA acc 0.8962 F1 0.8116 | LIVE acc 0.8902 F1 0.7862 | 312s  * best',
        'Ep 20/20 | loss 0.5581 | EMA acc 0.8962 F1 0.8075 | LIVE acc 0.8969 F1 0.7971 | 311s',
        '  VAL   acc=89.62%  macroF1=0.8116  wF1=0.8935  balAcc=0.7879  MELrec=0.6750  AUC=0.9799',
        '  TEST  acc=88.40%  macroF1=0.8026  wF1=0.8813  balAcc=0.7734  MELrec=0.6303  AUC=0.9788']),
    'log_06_fusion.png': ('01_fusion_v3 (final 4-backbone fusion)  |  Successfully ran in 63.8s  |  GPU T4 x2', [
        "fusion branches: ['swin', 'convnext', 'densenet', 'resnet']",
        "  feature dims (v2): {'swin': 768, 'convnext': 1024, 'densenet': 1920, 'resnet': 448}",
        '=== FULL FUSION (4 backbones + metadata), seed 42 ===',
        '  TEST acc=90.22%  macroF1=0.8183  wF1=0.9003  balAcc=0.7896  MELrec=0.7101  AUC=0.9794',
        '=== FULL FUSION (4 backbones + metadata), seed 43 ===',
        '  TEST acc=89.73%  macroF1=0.8168  wF1=0.8944  balAcc=0.7851  MELrec=0.6765  AUC=0.9739',
        '=== FULL FUSION (4 backbones + metadata), seed 44 ===',
        '  TEST acc=89.68%  macroF1=0.8193  wF1=0.8950  balAcc=0.7933  MELrec=0.6849  AUC=0.9763',
        'Fusion over seeds [42, 43, 44] (TEST, mean ± sd):',
        '  test_acc           0.8988 ± 0.0030',
        '  test_macro_f1      0.8182 ± 0.0013',
        '  test_weighted_f1   0.8966 ± 0.0033',
        'SEED ENSEMBLE (3 heads), TEST: acc=89.88%  macroF1=0.8172  wF1=0.8964  MELrec=0.6891  AUC=0.9790']),
    'log_07_ablation.png': ('07_ablation_v2  |  15 configurations x 3 seeds = 45 runs  |  Successfully ran in 438.9s', [
        'ABLATION SUMMARY — TEST set, mean ± sd over seeds [42, 43, 44]',
        'configuration                        accuracy %       macro-F1         MEL recall',
        'A0 full model (5 branches)         89.45 ± 0.10  0.8023 ± 0.0015  0.6681 ± 0.0210',
        'A- without swin                    88.36 ± 0.25  0.7927 ± 0.0088  0.6345 ± 0.0073',
        'A- without convnext                88.77 ± 0.10  0.7935 ± 0.0066  0.6597 ± 0.0084',
        'A- without efficientnet            89.88 ± 0.30  0.8182 ± 0.0013  0.6905 ± 0.0175',
        'A- without densenet                89.30 ± 0.20  0.8005 ± 0.0047  0.6807 ± 0.0111',
        'A- without resnet                  89.20 ± 0.40  0.8000 ± 0.0074  0.6933 ± 0.0183',
        'S- convnext only + metadata        88.86 ± 0.66  0.8004 ± 0.0126  0.6723 ± 0.0111',
        'B2 effective sampler + CE          89.32 ± 0.20  0.8013 ± 0.0088  0.6541 ± 0.0135',
        'C1 no metadata (images only)       89.27 ± 0.36  0.8031 ± 0.0080  0.6667 ± 0.0087']),
    'log_13_robustness.png': ('13_robustness_v3  |  test images degraded; heads and thresholds from clean data', [
        'Average drop vs clean over all degraded conditions (negative = worse):',
        '            accuracy  macro_f1  mel_recall  mal_auc  sens@0.95  spec@0.95',
        '2-backbone   -0.1165   -0.2475     -0.4206  -0.1021    -0.2139     0.0319',
        '4-backbone   -0.1069   -0.2267     -0.3769  -0.1006    -0.1900     0.0201',
        '',
        '4-backbone minus 2-backbone (average degraded drop): macro-F1 +0.0208,',
        '                                     malignant sensitivity@0.95 +0.0239',
        'Pre-registered rule -> choose 4-backbone']),
}

for fname, (title, lines) in LOGS.items():
    h = 0.32 + 0.17 * (len(lines) + 1)
    fig = plt.figure(figsize=(7.2, h))
    fig.patch.set_facecolor('#1e1e1e')
    fig.text(0.012, 1 - 0.14 / h, title, family='monospace', fontsize=7.6, color='#7ec699', va='top',
             weight='bold')
    for k, line in enumerate(lines):
        color = '#f0c674' if ('TEST' in line or 'rule' in line or 'mean' in line) else '#d4d4d4'
        fig.text(0.012, 1 - (0.34 + 0.17 * k) / h, line, family='monospace', fontsize=6.6, color=color,
                 va='top')
    fig.savefig(os.path.join(OUT, fname), dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)
print(sorted(f for f in os.listdir(OUT) if f.startswith('log_')))
