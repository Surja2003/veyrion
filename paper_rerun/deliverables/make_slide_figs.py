"""Wide (10 x 5.7 in) figures for the PBL slides, from the same logged numbers as the paper."""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
                     'font.size': 12, 'savefig.dpi': 200})
NL = chr(10)
BLUE, LIGHT, GREY, RED = '#2f5d95', '#a9bfdc', '#c9c9c9', '#b23a48'
CLS = ['NV', 'MEL', 'BKL', 'BCC', 'AKIEC', 'VASC', 'DF']

# ── 1. architecture, landscape ──
fig, ax = plt.subplots(figsize=(10, 5.7))
ax.set_xlim(0, 100); ax.set_ylim(0, 57); ax.axis('off')


def box(x, y, w, h, text, fc, fs=12):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2', fc=fc, ec='#333333', lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs)


def arrow(x0, y0, x1, y1):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle='-|>', lw=1.1, color='#333333', shrinkA=0, shrinkB=0))


box(1, 33, 14, 13, 'Dermoscopic' + NL + 'image' + NL + '448 × 448', '#e8eef7', 13)
box(1, 6, 14, 12, 'Metadata' + NL + 'age, sex,' + NL + 'localization', '#f3ece2', 13)
rows = [('Swin-T  (768-d)', 49), ('ConvNeXt-B  (1,024-d)', 40.5), ('DenseNet-201  (1,920-d)', 32),
        ('Multi-scale ResNet-34' + NL + '(448-d → 128-d)', 22.5)]
for name, y in rows:
    box(22, y - 3.2, 25, 6.4, name, '#dfe9f5', 11.5)
    arrow(15.5, 39.5, 21.6, y)
    arrow(47.5, y, 54.6, 31)
box(22, 4.5, 25, 9, 'Embeddings 16 + 8, + age' + NL + '→ FC, GELU, LN  (128-d)', '#efe4d3', 11.5)
arrow(15.5, 12, 21.6, 9)
arrow(47.5, 9, 54.6, 27)
ax.text(34.5, 55.3, 'fine-tuned separately, then frozen (features cached)', ha='center', fontsize=11, style='italic')
box(55, 22, 15, 14, 'Per-branch LN' + NL + '+ concatenation' + NL + '3,968-d', '#e6f0e6')
arrow(70.5, 29, 73.6, 29)
box(74, 22, 13, 14, 'MLP head' + NL + '1024 → 256' + NL + '→ 7', '#e6f0e6', 11.5)
arrow(87.5, 29, 89.6, 29)
box(90, 22, 9.5, 14, '7 classes' + NL + '(mean of' + NL + '3 seeds)', '#f7e6e6', 11.5)
ax.text(77, 16.5, 'focal loss (γ = 2)' + NL + '+ effective-number sampling',
        ha='center', fontsize=10.5, style='italic')
fig.savefig(os.path.join(OUT, 'slide_architecture.png'), bbox_inches='tight'); plt.close(fig)

# ── 2. results panel ──
fig = plt.figure(figsize=(10, 5.7))
stats = [('89.9%', 'test accuracy, 3-seed' + NL + 'mean (best seed 90.2%)'), ('0.818', 'macro-F1' + NL + '(best single: 0.803)'),
         ('0.80', 'melanoma recall' + NL + '(tuned operating point)'), ('94.5%', 'cancer referral' + NL + 'sensitivity (77% spec.)')]
for k, (big, small) in enumerate(stats):
    y = 0.80 - k * 0.235
    fig.patches.append(FancyBboxPatch((0.02, y - 0.075), 0.33, 0.19, boxstyle='round,pad=0.005,rounding_size=0.015',
                                      transform=fig.transFigure, fc='#eef3fa', ec='#c4d3e8', lw=1))
    fig.text(0.05, y + 0.03, big, fontsize=26, weight='bold', color=BLUE, va='center')
    fig.text(0.185, y + 0.03, small, fontsize=11, color='#333333', va='center')
ax = fig.add_axes([0.43, 0.17, 0.55, 0.72])
f1_cnx = [0.9499, 0.6593, 0.7963, 0.8139, 0.7059, 0.8485, 0.8444]
f1_fus = [0.9536, 0.7289, 0.8390, 0.8225, 0.6535, 0.8788, 0.8444]
x = np.arange(7); w = 0.38
ax.bar(x - w / 2, f1_cnx, w, label='ConvNeXt-B alone', color=LIGHT, edgecolor='#333333', lw=0.5)
ax.bar(x + w / 2, f1_fus, w, label='4-backbone fusion', color=BLUE, edgecolor='#333333', lw=0.5)
for xi, v in zip(x + w / 2, f1_fus):
    ax.text(xi, v + 0.01, f'{v:.2f}', ha='center', va='bottom', fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(CLS); ax.set_ylim(0.5, 1.03); ax.set_ylabel('F1-score (test, 2,025 images)')
ax.set_title('Per-class F1 on the lesion-disjoint test set', fontsize=12)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.09), ncol=2, frameon=False, fontsize=10.5)
ax.spines[['top', 'right']].set_visible(False)
fig.savefig(os.path.join(OUT, 'slide_results.png')); plt.close(fig)

# ── 3. ablation + robustness panel ──
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 5.7), gridspec_kw={'width_ratios': [1, 1.25]})
cfg = ['ResNet-34 alone', 'DenseNet-201 alone', 'Swin-T alone', 'ConvNeXt-B alone', 'Swin-T + ConvNeXt-B',
       '4-backbone fusion' + NL + '(final model)']
mf1 = [0.724, 0.766, 0.798, 0.800, 0.821, 0.818]
sd = [0.004, 0.002, 0.004, 0.013, 0.006, 0.001]
cols = [GREY] * 4 + [LIGHT] + [BLUE]
y = np.arange(len(cfg))[::-1]
a1.barh(y, mf1, xerr=sd, color=cols, edgecolor='#333333', lw=0.5, error_kw=dict(lw=0.8, capsize=2))
for yi, v in zip(y, mf1):
    a1.text(0.8285, yi, f'{v:.3f}', va='center', fontsize=9.5)
a1.set_yticks(y); a1.set_yticklabels(cfg, fontsize=10); a1.set_xlim(0.70, 0.84)
a1.set_xlabel('Test macro-F1 (mean ± SD, 3 seeds)'); a1.set_title('Single branch vs fusion (+ metadata)', fontsize=12)
a1.spines[['top', 'right']].set_visible(False)
conds = ['clean', 'blur', 'low-res', 'JPEG', 'noise', 'dim light']
s2 = [0.948, 0.667, 0.728, 0.862, 0.516, 0.897]          # mean of mild & severe
s4 = [0.945, 0.815, 0.842, 0.784, 0.450, 0.886]
x = np.arange(len(conds)); w = 0.38
a2.bar(x - w / 2, s2, w, label='2 backbones', color=GREY, edgecolor='#333333', lw=0.5)
a2.bar(x + w / 2, s4, w, label='4 backbones (final)', color=BLUE, edgecolor='#333333', lw=0.5)
a2.set_xticks(x); a2.set_xticklabels(conds, fontsize=10); a2.set_ylim(0, 1.08)
a2.set_ylabel('Cancer sensitivity (val-tuned threshold)'); a2.set_title('Phone-like degradation (mild + severe avg.)', fontsize=12)
a2.legend(frameon=False, fontsize=10, loc='upper right')
a2.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'slide_ablation_robustness.png')); plt.close(fig)
print('ok')

# ── 4. design decisions (why 4 backbones, why these numbers) ──
rows = [('5 → 4 backbones', 'All five: macro-F1 0.802' + NL + 'without EfficientNet-B4: 0.818 ± 0.001', 'EfficientNet-B4 removed'),
        ('Fusion vs. averaging', 'Feature fusion 0.818' + NL + 'probability averaging 0.800', 'Feature-level fusion'),
        ('4 vs. 2 backbones', 'Clean: 0.818 vs 0.821 (tie)' + NL + 'Phone-like drop: −0.227 vs −0.248 macro-F1', '4 kept (rule fixed in advance)'),
        ('Metadata branch', 'Without metadata 0.803 vs 0.802', 'Kept; no gain on HAM10000'),
        ('Tuning, TTA', 'Logit adj. 0.820, class biases 0.810,' + NL + 'TTA 0.815 — within seed spread', 'Not used'),
        ('Reported number', 'Best seed 90.22%' + NL + 'mean of 3 seeds 89.88 ± 0.30%', 'Mean (best seed shown)'),
        ('Earlier 90.3–90.6%', 'Epoch chosen on the reported images' + NL + '(no separate validation set)', 'Replaced by 89.88%')]
fig, ax = plt.subplots(figsize=(10, 5.7))
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis('off')
cols = [(1, 22, 'Decision'), (23, 48, 'Evidence (test set, 3 seeds)'), (71, 28, 'Outcome')]
top, rh = 97, 12.4
for x0, w, t in cols:
    ax.add_patch(plt.Rectangle((x0, top - 7), w, 7, fc=BLUE, ec='white'))
    ax.text(x0 + w / 2, top - 3.5, t, ha='center', va='center', color='white', fontsize=12.5, weight='bold')
for k, (a, b, c) in enumerate(rows):
    y = top - 7 - (k + 1) * rh
    fc = '#eef3fa' if k % 2 == 0 else 'white'
    for (x0, w, _), txt in zip(cols, (a, b, c)):
        ax.add_patch(plt.Rectangle((x0, y), w, rh, fc=fc, ec='#c4d3e8', lw=0.8))
        ax.text(x0 + w / 2, y + rh / 2, txt, ha='center', va='center', fontsize=11,
                weight='bold' if x0 == 1 else 'normal', color=BLUE if x0 == 71 else '#222222')
fig.savefig(os.path.join(OUT, 'slide_design_decisions.png'), bbox_inches='tight'); plt.close(fig)
print('ok design')
