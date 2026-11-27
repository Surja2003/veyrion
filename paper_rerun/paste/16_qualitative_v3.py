# ── Qualitative results: example test images with the fusion model's predictions ──────────
# No model and no GPU needed: reads the saved test predictions of the final fusion model and the
# HAM10000 images. Examples are chosen by a fixed rule (no hand-picking):
#   * correct: for every class, the correctly classified test image whose confidence is closest
#     to the median confidence of that class's correct predictions (a typical case, not the best);
#   * errors: the most frequent confusions (true -> predicted); for each, the image whose
#     predicted-class probability is the median among those errors.
import os, glob, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

IN_ROOT = os.environ.get('RERUN_INPUT', '/kaggle/input')
OUT = os.environ.get('RERUN_OUTPUT', '/kaggle/working')
os.makedirs(OUT, exist_ok=True)
CLASS_NAMES = ['nv', 'mel', 'bkl', 'bcc', 'akiec', 'vasc', 'df']
FULL = {'nv': 'Naevus (NV)', 'mel': 'Melanoma (MEL)', 'bkl': 'Benign keratosis (BKL)',
        'bcc': 'Basal cell carc. (BCC)', 'akiec': 'Actinic keratosis (AKIEC)', 'vasc': 'Vascular (VASC)',
        'df': 'Dermatofibroma (DF)'}
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
                     'font.size': 9, 'savefig.dpi': 300})


def find_first(names):
    for n in names:
        hits = sorted(glob.glob(os.path.join(IN_ROOT, '**', n), recursive=True))
        if hits:
            if len(hits) > 1:
                print(f'note: {n} found {len(hits)} times, using {hits[0]}')
            return hits[0]
    raise FileNotFoundError(f'none of {names} under {IN_ROOT}: attach the final fusion notebook output.')


pred_path = find_first(['v2_fusion_4b_ensemble_test_predictions.csv', 'v2_fusion_seed42_test_predictions.csv'])
df = pd.read_csv(pred_path)
print('predictions:', pred_path, len(df), 'test images')
assert len(df) == 2025, 'expected the 2,025-image lesion-disjoint test set'
P = df[[f'p_{c}' for c in CLASS_NAMES]].values
df['conf'] = P.max(1)
acc = (df['true'] == df['pred']).mean()
print(f'accuracy in this file: {acc:.4f}')

img_paths = {}
for p in glob.glob(os.path.join(IN_ROOT, '**', '*.jpg'), recursive=True):
    img_paths.setdefault(os.path.splitext(os.path.basename(p))[0], p)
missing = [i for i in df['image_id'] if i not in img_paths]
print(f'images found: {len(img_paths)}; test images missing: {len(missing)}')
assert not missing, 'attach the HAM10000 dataset (kmader/skin-cancer-mnist-ham10000)'


def median_pick(sub, col):
    """Row whose `col` is closest to the median of `col` in `sub`."""
    med = sub[col].median()
    return sub.iloc[(sub[col] - med).abs().argsort().iloc[0]]


def load(img_id, size=300):
    im = Image.open(img_paths[img_id]).convert('RGB')
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return im.resize((size, size))


def panel(fig, gs_img, gs_bar, row):
    ax = fig.add_subplot(gs_img)
    ax.imshow(load(row['image_id'])); ax.set_xticks([]); ax.set_yticks([])
    ok = row['true'] == row['pred']
    for s in ax.spines.values():
        s.set_edgecolor('#2a8f4a' if ok else '#c0392b'); s.set_linewidth(2.5)
    ax.set_title(f"True: {row['true'].upper()}\nPred: {row['pred'].upper()} ({row['conf']:.2f})",
                 fontsize=9, color='#1d1d1d' if ok else '#c0392b')
    probs = np.array([row[f'p_{c}'] for c in CLASS_NAMES])
    top = probs.argsort()[::-1][:3]
    bx = fig.add_subplot(gs_bar)
    cols = ['#1f4e79' if CLASS_NAMES[k] == row['pred'] else '#a9b8c9' for k in top]
    bx.barh(range(3)[::-1], probs[top], color=cols, height=0.7)
    bx.set_yticks(range(3)[::-1]); bx.set_yticklabels([CLASS_NAMES[k].upper() for k in top], fontsize=7.5)
    bx.set_xlim(0, 1); bx.tick_params(axis='x', labelsize=6.5)
    for k_, v in zip(range(3)[::-1], probs[top]):
        bx.text(min(v + 0.03, 0.80), k_, f'{v:.2f}', va='center', fontsize=7)
    bx.spines[['top', 'right']].set_visible(False)


def grid(rows, fname, title):
    n = len(rows)
    fig = plt.figure(figsize=(1.75 * n, 3.35))
    gs = fig.add_gridspec(2, n, height_ratios=[2.25, 1], hspace=0.42, wspace=0.35)
    for k, r in enumerate(rows):
        panel(fig, gs[0, k], gs[1, k], r)
    fig.suptitle(title, fontsize=10, y=1.02)
    fig.savefig(os.path.join(OUT, fname), bbox_inches='tight'); plt.close(fig)
    print('saved', fname)


# correct, one per class (typical confidence)
correct = []
for c in CLASS_NAMES:
    sub = df[(df['true'] == c) & (df['pred'] == c)]
    correct.append(median_pick(sub, 'conf'))
grid(correct, 'fig_qualitative_correct.png',
     'Correctly classified test images (one typical case per class; bars = top-3 probabilities)')

# errors: most frequent confusions
err = df[df['true'] != df['pred']]
pairs = err.groupby(['true', 'pred']).size().sort_values(ascending=False)
print('most frequent confusions:\n', pairs.head(8).to_string())
wrong = [median_pick(err[(err['true'] == t) & (err['pred'] == p)], 'conf') for (t, p) in pairs.index[:5]]
grid(wrong, 'fig_qualitative_errors.png',
     'Misclassified test images (the five most frequent confusions; red = wrong)')

# column-width figure for the two-column paper: cancer classes correct (top), top-3 confusions (bottom)
def small_panel(ax, row, fs=6.5):
    ax.imshow(load(row['image_id'], 220)); ax.set_xticks([]); ax.set_yticks([])
    ok = row['true'] == row['pred']
    for s_ in ax.spines.values():
        s_.set_edgecolor('#2a8f4a' if ok else '#c0392b'); s_.set_linewidth(1.8)
    probs = np.array([row[f'p_{c}'] for c in CLASS_NAMES])
    k2 = probs.argsort()[::-1][1]
    ax.set_title(f"T: {row['true'].upper()}  P: {row['pred'].upper()} {row['conf']:.2f}"
                 f"\n2nd: {CLASS_NAMES[k2].upper()} {probs[k2]:.2f}", fontsize=fs,
                 color='#1d1d1d' if ok else '#c0392b', pad=2)


by_class = {r['true']: r for r in correct}
top_row = [by_class[c] for c in ['mel', 'bcc', 'akiec']]
fig, axes = plt.subplots(2, 3, figsize=(3.4, 2.65))
for ax, r in zip(axes[0], top_row):
    small_panel(ax, r)
for ax, r in zip(axes[1], wrong[:3]):
    small_panel(ax, r)
fig.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.01, wspace=0.08, hspace=0.38)
fig.savefig(os.path.join(OUT, 'fig_qualitative_paper.png'), dpi=400); plt.close(fig)
print('saved fig_qualitative_paper.png')

pick = pd.DataFrame([dict(kind='correct', **r[['image_id', 'true', 'pred', 'conf']].to_dict()) for r in correct] +
                    [dict(kind='error', **r[['image_id', 'true', 'pred', 'conf']].to_dict()) for r in wrong])
pick.to_csv(os.path.join(OUT, 'qualitative_examples.csv'), index=False)
json.dump({'predictions_file': pred_path, 'accuracy': float(acc),
           'top_confusions': {f'{t}->{p}': int(n) for (t, p), n in pairs.head(8).items()}},
          open(os.path.join(OUT, 'qualitative_summary.json'), 'w'), indent=2)
print(pick.to_string(index=False))
