"""DARM system architecture (client / server / model), redrawn for the four-backbone model."""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'], 'font.size': 9})
NL = chr(10)
fig, ax = plt.subplots(figsize=(10, 5.7))
ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis('off')


def panel(y, h, title, fc, ec):
    ax.add_patch(FancyBboxPatch((2, y), 96, h, boxstyle='round,pad=0.2,rounding_size=0.8', fc=fc, ec=ec, lw=1.2))
    ax.text(4, y + h - 2.2, title, fontsize=10.5, weight='bold', color='#1f3b57', va='center')


def box(x, y, w, h, text, fc='white', ec='#555555', bold=False, color='black'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.15,rounding_size=0.5', fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=8.5, weight='bold' if bold else 'normal',
            color=color)


def down(x, y0, y1, label):
    ax.annotate('', xy=(x, y1), xytext=(x, y0), arrowprops=dict(arrowstyle='-|>', lw=1.4, color='#1f3b57'))
    ax.text(x + 1.5, (y0 + y1) / 2, label, fontsize=8, color='#444444', va='center')


ax.text(50, 59, 'DARM System Architecture', ha='center', fontsize=13, weight='bold')
panel(46, 10.5, 'CLIENT  ·  Flutter app (Android · Web · Windows)', '#f4f6f9', '#8a9bb0')
for k, t in enumerate(['Login' + NL + '(patient / clinic)', 'Capture / Upload', 'Crop &' + NL + 'fine-tune',
                       'Metadata' + NL + '(age · sex · site)', 'Results &' + NL + 'History']):
    box(5 + k * 18.6, 47.3, 16, 5.6, t)
down(36, 45.6, 41.4, 'HTTPS · image + metadata (multipart POST)')
panel(29.5, 11.5, 'SERVER  ·  FastAPI inference service (Docker / Hugging Face Spaces)', '#f4f6f9', '#8a9bb0')
for k, t in enumerate(['Auth (JWT)' + NL + '/auth/login', 'Preprocess' + NL + 'resize 448 · normalise',
                       'Metadata' + NL + 'encoder', 'Uncertainty' + NL + '(entropy, MC-Dropout)']):
    box(5 + k * 23.3, 30.8, 20.5, 6.2, t)
down(36, 29.1, 24.9, 'features → fusion → probabilities (JSON)')
panel(1.5, 23, 'MODEL  ·  Four-backbone feature fusion  →  7-class softmax', '#eaf4f4', '#4f9a9a')
for k, t in enumerate(['Swin-T' + NL + '768', 'ConvNeXt-B' + NL + '1024', 'DenseNet-201' + NL + '1920',
                       'ResNet-34*' + NL + '448 → 128']):
    box(5 + k * 17.5, 12.5, 15.5, 6.5, t)
box(76, 12.5, 19, 6.5, 'EfficientNet-B4' + NL + 'removed (ablation)', fc='#f7f7f7', ec='#bbbbbb', color='#999999')
box(10, 3.5, 37, 6.5, 'Fusion head' + NL + '(3968 → 1024 → 256 → 7) × 3 seeds', fc='#e9f6f6', ec='#2a8f8f', bold=True,
    color='#1d6f6f')
box(54, 3.5, 22, 6.5, 'Metadata MLP' + NL + '→ 128')
ax.text(4, 0.2, '*ResNet-34 = multi-scale branch (GAP over layers 1–3 = 64+128+256 = 448), projected to 128 in the fusion head.',
        fontsize=7.5, style='italic', color='#555555')
fig.savefig(os.path.join(OUT, 'system_architecture_v3.png'), dpi=200, bbox_inches='tight')
print('ok')
