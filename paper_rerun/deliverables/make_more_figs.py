"""Redraw report Figs. 4.3, 7.1 and 7.2 for the four-backbone model (same visual style as the originals)."""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'], 'font.size': 9})
NL = chr(10)
TEAL_FC, TEAL_EC, TEAL_TX = '#e3f3f3', '#2a8f8f', '#1d6f6f'


def mkbox(ax, x, y, w, h, text, fc='white', ec='#444444', color='black', bold=False, fs=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.15,rounding_size=0.6', fc=fc, ec=ec, lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, color=color,
            weight='bold' if bold else 'normal')


# ── Fig. 4.3: why several backbones ──
fig, ax = plt.subplots(figsize=(9, 4.2)); ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis('off')
ax.text(50, 44, 'Why Four Backbones: Complementary Representations', ha='center', fontsize=12, weight='bold')
items = [('Swin-T', 'Global attention' + NL + 'lesion asymmetry,' + NL + 'pigment layout', '#d7ecf3'),
         ('ConvNeXt-B', 'Wide-context CNN' + NL + 'border & shape', '#d7ecf3'),
         ('DenseNet-201', 'Feature reuse' + NL + 'diffuse cues', '#d7ecf3'),
         ('ResNet-34', 'Multi-scale: low /' + NL + 'mid / high edges' + NL + '→ structure', '#d7ecf3')]
for k, (name, desc, fc) in enumerate(items):
    x = 4 + k * 19
    mkbox(ax, x, 25, 16, 13, '', fc=fc, ec='#8fb9c9')
    ax.text(x + 8, 34.8, name, ha='center', fontsize=8.6, weight='bold')
    ax.text(x + 8, 29.5, desc, ha='center', va='center', fontsize=8)
mkbox(ax, 80, 25, 16, 13, '', fc='#f2f2f2', ec='#c0c0c0')
ax.text(88, 34.8, 'EfficientNet-B4', ha='center', fontsize=8.6, weight='bold', color='#999999')
ax.text(88, 29.5, 'Removed: lowered' + NL + 'macro-F1 (0.802 →' + NL + '0.818 without it)', ha='center', va='center',
        fontsize=7.8, color='#888888')
ax.text(50, 20.5, 'Different inductive biases → errors are de-correlated → fusion averages them out', ha='center',
        fontsize=10, weight='bold', color=TEAL_TX)
ax.text(50, 16.2, 'Ablation on the held-out test set (3 seeds): removing Swin-T or ConvNeXt-B costs ~0.01 macro-F1,'
        + NL + 'removing DenseNet-201 or ResNet-34 ~0.002; every single backbone alone is clearly weaker.',
        ha='center', va='center', fontsize=8.5)
bars = [('best single backbone', 0.803, '#8c8c8c'), ('probability averaging', 0.800, '#1f4e79'),
        ('4-backbone fusion', 0.818, TEAL_EC)]
for k, (lab, v, c) in enumerate(bars):
    x = 22 + k * 20
    h = (v - 0.78) * 260
    ax.add_patch(plt.Rectangle((x, 2.5), 12, h, fc=c, ec='#333333', lw=0.6))
    ax.text(x + 6, 2.5 + h + 0.6, f'{v:.3f}', ha='center', fontsize=8)
    ax.text(x + 6, 0.6, lab, ha='center', fontsize=7.6)
ax.text(85, 6, 'test macro-F1' + NL + '(2,025 images)', ha='center', fontsize=8, style='italic', color='#555555')
fig.savefig(os.path.join(OUT, 'report_fig43_why.png'), dpi=200, bbox_inches='tight'); plt.close(fig)

# ── Fig. 7.1: overall block diagram ──
fig, ax = plt.subplots(figsize=(9, 2.8)); ax.set_xlim(0, 100); ax.set_ylim(0, 30); ax.axis('off')
ax.text(50, 28.3, 'Overall Block Diagram', ha='center', fontsize=12, weight='bold')
steps = [('Dermoscopic /' + NL + 'skin image', 'white', '#444444', 'black', False),
         ('Pre-processing' + NL + '448×448 · norm', 'white', '#444444', 'black', False),
         ('Four pretrained' + NL + 'backbones', TEAL_FC, TEAL_EC, TEAL_TX, True),
         ('Feature fusion' + NL + '3,968-D', TEAL_FC, TEAL_EC, TEAL_TX, True),
         ('7-class' + NL + 'softmax', 'white', '#444444', 'black', False),
         ('Risk / referral' + NL + '+ uncertainty', 'white', '#1f4e79', '#1f4e79', True)]
for k, (t, fc, ec, col, b) in enumerate(steps):
    x = 1 + k * 16.6
    mkbox(ax, x, 15, 14, 8, t, fc=fc, ec=ec, color=col, bold=b, fs=7.6)
    if k:
        ax.annotate('', xy=(x - 0.2, 19), xytext=(x - 2.4, 19), arrowprops=dict(arrowstyle='-|>', lw=1.1))
mkbox(ax, 43, 1.5, 16, 7, 'Patient metadata' + NL + 'age · sex · body site', fc='#f4f6f9', ec='#8a9bb0')
ax.annotate('', xy=(57.6, 14.8), xytext=(54.5, 8.7), arrowprops=dict(arrowstyle='-|>', lw=1.1, ls='--'))
fig.savefig(os.path.join(OUT, 'report_fig71_block.png'), dpi=200, bbox_inches='tight'); plt.close(fig)

# ── Fig. 7.2: end-to-end inference pipeline ──
lines = ['1  Capture / upload image (camera · gallery · file)',
         '2  Crop to lesion + fine-tune (brightness · contrast · sharpen)',
         '3  Enter metadata (age, sex, body site) — optional',
         '4  Upload to API  →  resize 448×448  ·  ImageNet normalise',
         '5  Four backbones extract features (FP16)',
         '6  Concatenate → 3,968-D  (768 + 1024 + 1920 + 128 + 128)',
         '7  Fusion head (3 seeds averaged) → 7 class probabilities',
         '8  Entropy / MC-Dropout → per-class uncertainty',
         '9  Map to risk band + combined cancer probability',
         '10  Return JSON → app renders result']
fig, ax = plt.subplots(figsize=(7, 6.4)); ax.set_xlim(0, 100); ax.set_ylim(0, 105); ax.axis('off')
ax.text(50, 102, 'End-to-End Inference Pipeline', ha='center', fontsize=12, weight='bold')
for k, t in enumerate(lines):
    y = 91 - k * 9.6
    teal = k in (4, 5, 6)
    ax.add_patch(FancyBboxPatch((4, y), 92, 6.4, boxstyle='round,pad=0.1,rounding_size=0.5',
                                fc=TEAL_FC if teal else '#f4f6f9', ec=TEAL_EC if teal else '#8a9bb0', lw=1))
    ax.text(6, y + 3.2, t, va='center', fontsize=8.6, color=TEAL_TX if teal else '#1f3b57',
            weight='bold' if teal else 'normal')
    if k < len(lines) - 1:
        ax.annotate('', xy=(50, y - 2.9), xytext=(50, y - 0.2), arrowprops=dict(arrowstyle='-|>', lw=1, color='#1f3b57'))
fig.savefig(os.path.join(OUT, 'report_fig72_pipeline.png'), dpi=200, bbox_inches='tight'); plt.close(fig)
print('ok')
