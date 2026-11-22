"""Paper figures, drawn from the numbers logged by the Kaggle runs (01_fusion_v3, 05, 13).
All figures are sized for one IEEE column (3.4 in wide)."""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
                     'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
                     'savefig.dpi': 300, 'savefig.bbox': 'tight'})
CLS = ['NV', 'MEL', 'BKL', 'BCC', 'AKIEC', 'VASC', 'DF']
NL = chr(10)

# ── Fig. 1: architecture (top to bottom) ─────────────────────────────────────
fig, ax = plt.subplots(figsize=(3.4, 4.1))
ax.set_xlim(0, 100); ax.set_ylim(0, 120); ax.axis('off')


def box(x, y, w, h, text, fc, fs=7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.5',
                                fc=fc, ec='#333333', lw=0.7))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs)


def arrow(x0, y0, x1, y1):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle='-|>', lw=0.7, color='#333333', shrinkA=0, shrinkB=0))


box(4, 106, 54, 11, 'Dermoscopic image, 448 × 448', '#e8eef7')
box(64, 106, 33, 11, 'Metadata: age,' + NL + 'sex, localization', '#f3ece2')
cols = [('Swin-T', '768-d', 2), ('ConvNeXt' + NL + '-B', '1,024-d', 17.5), ('DenseNet' + NL + '-201', '1,920-d', 33),
        ('ResNet-34' + NL + 'multi-' + NL + 'scale', '448→128', 48.5)]
for name, dim, x in cols:
    box(x, 76, 13.5, 20, name + NL + dim, '#dfe9f5', fs=5.4)
    arrow(31, 105.5, x + 6.75, 96.5)
    arrow(x + 6.75, 75.5, 40, 63.5)
box(66, 76, 29, 20, 'Embeddings' + NL + '16 + 8, + age' + NL + '→ FC, GELU,' + NL + 'LN: 128-d', '#efe4d3', fs=6.3)
arrow(80.5, 105.5, 80.5, 96.5)
arrow(80.5, 75.5, 52, 63.5)
box(16, 50, 68, 13, 'Per-branch LayerNorm + concatenation' + NL + '(3,968-d fused vector)', '#e6f0e6', fs=6.5)
arrow(50, 49.5, 50, 41.5)
box(16, 27, 68, 14, 'MLP head 1,024 → 256 → 7' + NL + '(LayerNorm, GELU, dropout 0.4 / 0.3)', '#e6f0e6', fs=6.5)
arrow(50, 26.5, 50, 18.5)
box(16, 5, 68, 13, 'Softmax over 7 classes;' + NL + 'mean of 3 seed heads', '#f7e6e6', fs=6.5)
ax.text(50, 0.5, 'Head trained with effective-number sampling and focal loss (γ = 2)', ha='center',
        fontsize=5.8, style='italic')
fig.savefig(os.path.join(OUT, 'fig1_architecture.png')); plt.close(fig)

# ── Fig. 2: confusion matrix, seed ensemble, test set ────────────────────────
cm = np.array([[1295, 25, 5, 5, 1, 0, 1],
               [59, 164, 11, 3, 1, 0, 0],
               [20, 12, 185, 7, 6, 0, 0],
               [3, 3, 2, 95, 6, 1, 0],
               [3, 3, 8, 7, 33, 0, 0],
               [3, 2, 0, 2, 0, 29, 0],
               [1, 3, 0, 2, 0, 0, 19]])
rn = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(3.2, 2.9))
im = ax.imshow(rn, cmap='Blues', vmin=0, vmax=1)
for i in range(7):
    for j in range(7):
        ax.text(j, i, cm[i, j], ha='center', va='center', fontsize=7,
                color='white' if rn[i, j] > 0.55 else 'black')
ax.set_xticks(range(7)); ax.set_xticklabels(CLS, rotation=45, ha='right', fontsize=7)
ax.set_yticks(range(7)); ax.set_yticklabels(CLS, fontsize=7)
ax.set_xlabel('Predicted class'); ax.set_ylabel('True class')
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cb.ax.tick_params(labelsize=7)
cb.set_label('Row-normalized recall', fontsize=7)
fig.savefig(os.path.join(OUT, 'fig2_confusion_matrix.png')); plt.close(fig)

# ── Fig. 3: per-class F1, best single backbone vs fusion ensemble ───────────
f1_cnx = [0.9499, 0.6593, 0.7963, 0.8139, 0.7059, 0.8485, 0.8444]
f1_fus = [0.9536, 0.7289, 0.8390, 0.8225, 0.6535, 0.8788, 0.8444]
x = np.arange(7); w = 0.38
fig, ax = plt.subplots(figsize=(3.4, 2.1))
ax.bar(x - w / 2, f1_cnx, w, label='ConvNeXt-B alone', color='#a9bfdc', edgecolor='#333333', lw=0.4)
ax.bar(x + w / 2, f1_fus, w, label='Feature fusion (ensemble)', color='#2f5d95', edgecolor='#333333', lw=0.4)
for xi, v in zip(x + w / 2, f1_fus):
    ax.text(xi, v + 0.012, f'{v:.2f}', ha='center', va='bottom', fontsize=6)
ax.set_xticks(x); ax.set_xticklabels(CLS, fontsize=7)
ax.set_ylim(0.5, 1.05); ax.set_ylabel('F1-score (test)')
ax.legend(fontsize=6.5, loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)
ax.spines[['top', 'right']].set_visible(False)
fig.savefig(os.path.join(OUT, 'fig3_per_class_f1.png')); plt.close(fig)

# ── Fig. 4: robustness to phone-like degradation ─────────────────────────────
conds = ['clean', 'blur-m', 'blur-s', 'jpeg-m', 'jpeg-s', 'lowres-m', 'lowres-s', 'noise-m', 'noise-s',
         'light-m', 'light-s']
f1_2 = [0.8214, 0.5142, 0.3861, 0.7189, 0.6427, 0.5844, 0.4374, 0.5884, 0.3950, 0.7830, 0.6889]
f1_4 = [0.8172, 0.5525, 0.4555, 0.7232, 0.6410, 0.6033, 0.4923, 0.5909, 0.3814, 0.7834, 0.6822]
se_2 = [0.9478, 0.6891, 0.6443, 0.8881, 0.8358, 0.7662, 0.6891, 0.7065, 0.3259, 0.9502, 0.8433]
se_4 = [0.9453, 0.8060, 0.8234, 0.8408, 0.7264, 0.8308, 0.8532, 0.7090, 0.1915, 0.9403, 0.8308]
fig, axs = plt.subplots(2, 1, figsize=(3.4, 4.0))
x = np.arange(len(conds)); w = 0.38
for a, (v2, v4, lab) in zip(axs, [(f1_2, f1_4, 'Macro-F1 (7 classes)'),
                                  (se_2, se_4, 'Malignant sensitivity' + NL + '(threshold from clean val)')]):
    a.bar(x - w / 2, v2, w, label='2 backbones (Swin + ConvNeXt)', color='#c9c9c9', edgecolor='#333333', lw=0.4)
    a.bar(x + w / 2, v4, w, label='4 backbones (final)', color='#2f5d95', edgecolor='#333333', lw=0.4)
    a.set_xticks(x); a.set_xticklabels(conds, rotation=45, ha='right', fontsize=6)
    a.set_ylim(0, 1.0); a.set_ylabel(lab, fontsize=7)
    a.spines[['top', 'right']].set_visible(False)
axs[0].legend(fontsize=6, loc='upper right', frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'fig4_robustness.png')); plt.close(fig)
print('saved to', OUT, sorted(os.listdir(OUT)))
