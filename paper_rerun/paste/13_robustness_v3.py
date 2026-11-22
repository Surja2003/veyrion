# ── Shared helpers: paths, seeding, EMA, metrics ─────────────────────────────
import os, gc, json, time, copy, random, glob
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (f1_score, accuracy_score, classification_report,
                             confusion_matrix, balanced_accuracy_score, roc_auc_score)

CLASS_NAMES = ['nv', 'mel', 'bkl', 'bcc', 'akiec', 'vasc', 'df']
MINORITY = ['akiec', 'vasc', 'df']          # three smallest classes
SPLITS = ['train', 'val', 'test']

IN_ROOT = os.environ.get('RERUN_INPUT', '/kaggle/input')
OUT = os.environ.get('RERUN_OUTPUT', '/kaggle/working')
SMOKE = os.environ.get('RERUN_SMOKE') == '1'   # tiny local test run, never set on Kaggle
os.makedirs(OUT, exist_ok=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_AMP = device.type == 'cuda'
print(f'device={device}  amp={USE_AMP}  input={IN_ROOT}  output={OUT}  smoke={SMOKE}')


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


def find_one(name, root=None):
    """Return the single file called `name` under the inputs. Refuse to guess."""
    root = root or IN_ROOT
    hits = sorted(set(glob.glob(os.path.join(root, '**', name), recursive=True)))
    if not hits:
        raise FileNotFoundError(f'{name} not found under {root}. Attach the notebook that produces it.')
    if len(hits) > 1:
        raise RuntimeError(f'{name} found {len(hits)} times:\n  ' + '\n  '.join(hits) +
                           '\nDetach the extra input so exactly one copy is attached.')
    return hits[0]


def load_split_csvs():
    dfs = {s: pd.read_csv(find_one(f'{s}_v2.csv')) for s in SPLITS}
    for s, d in dfs.items():
        print(f'  {s:5s}: {len(d):5d} images  <- {find_one(f"{s}_v2.csv")}')
    return dfs


class ModelEMA:
    """EMA of weights with warm-up; BatchNorm buffers are copied, not averaged.

    Warm-up: decay_t = min(decay, (1+t)/(10+t)), so early on the EMA follows the live
    model instead of staying anchored to the random initial head.
    """
    def __init__(self, model, decay=0.999):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay, self.updates = decay, 0

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = min(self.decay, (1 + self.updates) / (10 + self.updates))
        for e, m in zip(self.ema.parameters(), model.parameters()):
            e.mul_(d).add_(m.detach(), alpha=1 - d)
        for e, m in zip(self.ema.buffers(), model.buffers()):
            e.copy_(m)


def effective_number_weights(labels, beta=0.9999):
    """Class-balanced weights of Cui et al. (CVPR 2019), normalised to sum to 7."""
    counts = np.bincount(labels, minlength=7).astype(float)
    w = (1.0 - beta) / (1.0 - np.power(beta, counts))
    return w / w.sum() * 7


def metrics_from_preds(y_true, y_pred, probs=None):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    per_f1 = f1_score(y_true, y_pred, average=None, labels=range(7), zero_division=0)
    rep = classification_report(y_true, y_pred, labels=range(7), target_names=CLASS_NAMES,
                                digits=4, output_dict=True, zero_division=0)
    m = {
        'accuracy': accuracy_score(y_true, y_pred),
        'macro_f1': f1_score(y_true, y_pred, average='macro', zero_division=0),
        'weighted_f1': f1_score(y_true, y_pred, average='weighted', zero_division=0),
        'balanced_acc': balanced_accuracy_score(y_true, y_pred),
        'mel_recall': rep['mel']['recall'],
        'minority_f1': float(np.mean([per_f1[CLASS_NAMES.index(c)] for c in MINORITY])),
        'report': rep,
        'confusion_matrix': confusion_matrix(y_true, y_pred, labels=range(7)).tolist(),
    }
    if probs is not None and len(np.unique(y_true)) == 7:
        m['macro_auc'] = roc_auc_score(y_true, probs, multi_class='ovr', average='macro')
    return m


def short(m):
    s = (f"acc={m['accuracy']*100:.2f}%  macroF1={m['macro_f1']:.4f}  "
         f"wF1={m['weighted_f1']:.4f}  balAcc={m['balanced_acc']:.4f}  MELrec={m['mel_recall']:.4f}")
    if 'macro_auc' in m:
        s += f"  AUC={m['macro_auc']:.4f}"
    return s


def save_json(obj, name):
    path = os.path.join(OUT, name)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2, default=float)
    print(f'  saved {path}')

# ── Backbone fine-tuning, model selection on val_v2, feature extraction ──────
from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torchvision import transforms, models

IMG_SIZE = 64 if SMOKE else 448
BATCH = 4 if SMOKE else 16
ACC_STEPS = 2 if SMOKE else 4            # effective batch 64
WORKERS = 0 if SMOKE else 2
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
BICUBIC = transforms.InterpolationMode.BICUBIC
BILINEAR = transforms.InterpolationMode.BILINEAR


def build_image_map():
    m = {}
    for r, _, fs in os.walk(IN_ROOT):
        for f in fs:
            if f.lower().endswith('.jpg'):
                m.setdefault(os.path.splitext(f)[0], os.path.join(r, f))
    print(f'  images found: {len(m)}')
    return m


class ImageDS(Dataset):
    def __init__(self, df, img_map, tf):
        self.ids, self.y = df['image_id'].values, df['label'].values.astype(int)
        self.img_map, self.tf = img_map, tf
        missing = [i for i in self.ids if i not in img_map]
        if missing:
            raise FileNotFoundError(f'{len(missing)} images missing, e.g. {missing[:3]}. Attach HAM10000.')

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        img = Image.open(self.img_map[self.ids[i]]).convert('RGB')
        return self.tf(img), self.y[i]


def tf_randaug(interp=BILINEAR):
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE), interpolation=interp),
        transforms.RandAugment(num_ops=2, magnitude=9),
        transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.1))])


def tf_geometric(interp=BICUBIC):
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE), interpolation=interp),
        transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
        transforms.RandomRotation(180),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.08),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def tf_eval(interp=BILINEAR):
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE), interpolation=interp),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def set_bn_eval(model):
    for mod in model.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            mod.eval()


@torch.no_grad()
def predict(model, spec, loader, want_feats=False):
    model.eval()
    probs, feats, ys = [], [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=USE_AMP):
            f = spec['feats'](model, x)
            logits = spec['head'](model, f)
        probs.append(torch.softmax(logits.float(), 1).cpu())
        ys.append(y)
        if want_feats:
            feats.append(f.float().cpu())
    out = (torch.cat(probs).numpy(), torch.cat(ys).numpy())
    return out + ((torch.cat(feats).numpy(),) if want_feats else ())


def run_backbone(spec, seed=42):
    name = spec['name']
    epochs = 1 if SMOKE else spec['epochs']
    print('=' * 70 + f'\nBACKBONE {name.upper()} | epochs={epochs} | img={IMG_SIZE} | '
          f'batch={BATCH}x{ACC_STEPS} | sampler={spec["sampler"]}\n' + '=' * 70)
    seed_everything(seed)
    dfs = load_split_csvs()
    img_map = build_image_map()

    train_ds = ImageDS(dfs['train'], img_map, spec['train_tf'])
    eval_sets = {s: ImageDS(dfs[s], img_map, spec['eval_tf']) for s in SPLITS}
    if spec['sampler'] == 'effective':
        w = effective_number_weights(train_ds.y)
        sampler = WeightedRandomSampler(torch.tensor(w[train_ds.y], dtype=torch.double),
                                        len(train_ds), replacement=True)
        train_loader = DataLoader(train_ds, BATCH, sampler=sampler, num_workers=WORKERS,
                                  pin_memory=True, drop_last=True)
        print('  effective-number sampling weights:', np.round(w, 4).tolist())
    else:
        train_loader = DataLoader(train_ds, BATCH, shuffle=True, num_workers=WORKERS,
                                  pin_memory=True, drop_last=True)
    eval_loaders = {s: DataLoader(d, 32, shuffle=False, num_workers=WORKERS, pin_memory=True)
                    for s, d in eval_sets.items()}

    model = spec['build']().to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f'  trainable params: {n_train:,} / {n_all:,}')

    opt = torch.optim.AdamW(spec['param_groups'](model), weight_decay=spec['wd'])
    warm = 2 if epochs > 4 else 0
    cosine = CosineAnnealingLR(opt, T_max=max(1, epochs - warm), eta_min=1e-6)
    sched = (SequentialLR(opt, [LinearLR(opt, start_factor=0.1, total_iters=warm), cosine], [warm])
             if warm else cosine)
    ema = ModelEMA(model, decay=0.999)
    scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)

    best_f1, best_epoch, best_state, history = -1.0, -1, None, []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        if spec['freeze_bn']:
            set_bn_eval(model)
        opt.zero_grad(set_to_none=True)
        run_loss, n = 0.0, 0
        for i, (x, y) in enumerate(train_loader):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=USE_AMP):
                logits = spec['head'](model, spec['feats'](model, x))
                loss = F.cross_entropy(logits.float(), y, label_smoothing=spec['label_smoothing'])
            scaler.scale(loss / ACC_STEPS).backward()
            if (i + 1) % ACC_STEPS == 0:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update()
                opt.zero_grad(set_to_none=True)
                ema.update(model)
            run_loss += loss.item(); n += 1
        sched.step()

        p_ema, y_val = predict(ema.ema, spec, eval_loaders['val'])
        p_live, _ = predict(model, spec, eval_loaders['val'])
        m_ema = metrics_from_preds(y_val, p_ema.argmax(1))
        m_live = metrics_from_preds(y_val, p_live.argmax(1))
        mark = ''
        if m_ema['macro_f1'] > best_f1:
            best_f1, best_epoch = m_ema['macro_f1'], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in ema.ema.state_dict().items()}
            torch.save(best_state, os.path.join(OUT, f'v2_{name}_best.pth'))
            mark = '  * best'
        history.append({'epoch': epoch, 'train_loss': run_loss / max(n, 1),
                        'val_acc_ema': m_ema['accuracy'], 'val_f1_ema': m_ema['macro_f1'],
                        'val_acc_live': m_live['accuracy'], 'val_f1_live': m_live['macro_f1'],
                        'lr': opt.param_groups[0]['lr'], 'sec': time.time() - t0})
        print(f"Ep {epoch:02d}/{epochs} | loss {run_loss / max(n, 1):.4f} | "
              f"EMA acc {m_ema['accuracy']:.4f} F1 {m_ema['macro_f1']:.4f} | "
              f"LIVE acc {m_live['accuracy']:.4f} F1 {m_live['macro_f1']:.4f} | "
              f"{time.time() - t0:.0f}s{mark}")
    pd.DataFrame(history).to_csv(os.path.join(OUT, f'v2_{name}_history.csv'), index=False)

    # ── reload best EMA weights, evaluate once on val and test, cache features ──
    ema.ema.load_state_dict(best_state)
    summary = {'backbone': name, 'seed': seed, 'best_epoch': best_epoch,
               'selection': 'EMA val_v2 macro-F1', 'epochs': epochs}
    for s in SPLITS:
        probs, ys, feats = predict(ema.ema, spec, eval_loaders[s], want_feats=True)
        assert (ys == dfs[s]['label'].values).all(), f'label order mismatch in {s}'
        np.save(os.path.join(OUT, f'v2_{name}_{s}.npy'), feats.astype(np.float32))
        np.save(os.path.join(OUT, f'v2_{name}_{s}_probs.npy'), probs.astype(np.float32))
        dfs[s][['image_id', 'label']].to_csv(os.path.join(OUT, f'v2_{name}_{s}_ids.csv'), index=False)
        print(f'  {s:5s}: features {feats.shape} saved')
        if s != 'train':
            m = metrics_from_preds(ys, probs.argmax(1), probs)
            summary[s] = m
            print(f'  {s.upper():5s} {short(m)}')
    test_probs = np.load(os.path.join(OUT, f'v2_{name}_test_probs.npy'))
    print('\nTEST classification report (best EMA checkpoint, evaluated once):')
    print(classification_report(dfs['test']['label'].values, test_probs.argmax(1), labels=range(7),
                                target_names=CLASS_NAMES, digits=4, zero_division=0))
    save_json(summary, f'v2_{name}_summary.json')
    del model, ema; gc.collect(); torch.cuda.empty_cache()
    return summary

# ── The five visual backbones (same recipes as the original runs) ────────────
def _w(weights):
    return None if SMOKE else weights          # no downloads in the local smoke test


def _unfreeze_non_bn(module):
    for mod in module.modules():
        if not isinstance(mod, nn.modules.batchnorm._BatchNorm):
            for p in mod.parameters(recurse=False):
                p.requires_grad = True


def spec_swin():
    def build():
        m = models.swin_t(weights=_w(models.Swin_T_Weights.DEFAULT))
        m.head = nn.Linear(m.head.in_features, 7)
        return m
    return dict(
        name='swin', build=build,
        feats=lambda m, x: m.flatten(m.avgpool(m.permute(m.norm(m.features(x))))),   # 768
        head=lambda m, f: m.head(f),
        param_groups=lambda m: [
            {'params': m.features.parameters(), 'lr': 5e-5},
            {'params': m.norm.parameters(), 'lr': 5e-5},
            {'params': m.head.parameters(), 'lr': 5e-4}],
        wd=1e-3, epochs=20, sampler='shuffle', label_smoothing=0.1, freeze_bn=False,
        train_tf=tf_randaug(), eval_tf=tf_eval())


def spec_convnext():
    def build():
        m = models.convnext_base(weights=_w(models.ConvNeXt_Base_Weights.DEFAULT))
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, 7)
        return m
    lrs = [1e-5, 1e-5, 1e-5, 2e-5, 2e-5, 3e-5, 5e-5, 8e-5]
    return dict(
        name='convnext', build=build,
        feats=lambda m, x: m.classifier[1](m.classifier[0](m.avgpool(m.features(x)))),  # 1024
        head=lambda m, f: m.classifier[2](f),
        param_groups=lambda m: [{'params': m.features[i].parameters(), 'lr': lr}
                                for i, lr in enumerate(lrs)] +
                               [{'params': m.classifier.parameters(), 'lr': 5e-4}],
        wd=1e-3, epochs=20, sampler='shuffle', label_smoothing=0.1, freeze_bn=False,
        train_tf=tf_randaug(), eval_tf=tf_eval())


class MultiScaleResNet34(nn.Module):
    """ResNet-34 stem..layer3; GAP of layer1/2/3 concatenated = 64+128+256 = 448."""
    def __init__(self):
        super().__init__()
        base = models.resnet34(weights=_w(models.ResNet34_Weights.DEFAULT))
        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1, self.layer2, self.layer3 = base.layer1, base.layer2, base.layer3
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(448, 7)

    def forward_features(self, x):
        x1 = self.layer1(self.stem(x)); x2 = self.layer2(x1); x3 = self.layer3(x2)
        return torch.cat([self.pool(t).flatten(1) for t in (x1, x2, x3)], 1)

    def forward(self, x):
        return self.classifier(self.forward_features(x))


def spec_resnet():
    return dict(
        name='resnet', build=MultiScaleResNet34,
        feats=lambda m, x: m.forward_features(x),                                      # 448
        head=lambda m, f: m.classifier(f),
        param_groups=lambda m: [
            {'params': m.stem.parameters(), 'lr': 1e-5},
            {'params': m.layer1.parameters(), 'lr': 1e-5},
            {'params': m.layer2.parameters(), 'lr': 5e-5},
            {'params': m.layer3.parameters(), 'lr': 1e-4},
            {'params': m.classifier.parameters(), 'lr': 5e-4}],
        wd=1e-3, epochs=20, sampler='shuffle', label_smoothing=0.1, freeze_bn=False,
        train_tf=tf_randaug(), eval_tf=tf_eval())


def spec_efficientnet():
    def build():
        m = models.efficientnet_b4(weights=_w(models.EfficientNet_B4_Weights.DEFAULT))
        for p in m.parameters():
            p.requires_grad = False
        for i in [5, 6, 7, 8]:                    # blocks 0-4 stay frozen; BN frozen everywhere
            _unfreeze_non_bn(m.features[i])
        m.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(1792, 7))
        return m
    return dict(
        name='efficientnet', build=build,
        feats=lambda m, x: torch.flatten(m.avgpool(m.features(x)), 1),                # 1792
        head=lambda m, f: m.classifier(f),
        param_groups=lambda m: [
            {'params': [p for i in [5, 6, 7, 8] for p in m.features[i].parameters()
                        if p.requires_grad], 'lr': 1e-4},
            {'params': m.classifier.parameters(), 'lr': 1e-3}],
        wd=1e-4, epochs=30, sampler='effective', label_smoothing=0.0, freeze_bn=True,
        train_tf=tf_geometric(), eval_tf=tf_eval(BICUBIC))


def spec_densenet():
    def build():
        m = models.densenet201(weights=_w(models.DenseNet201_Weights.DEFAULT))
        for p in m.parameters():
            p.requires_grad = False
        for blk in [m.features.denseblock3, m.features.transition3, m.features.denseblock4]:
            _unfreeze_non_bn(blk)
        m.classifier = nn.Linear(1920, 7)
        return m
    return dict(
        name='densenet', build=build,
        feats=lambda m, x: torch.flatten(F.adaptive_avg_pool2d(F.relu(m.features(x)), 1), 1),  # 1920
        head=lambda m, f: m.classifier(f),
        param_groups=lambda m: [
            {'params': [p for p in m.features.parameters() if p.requires_grad], 'lr': 1e-4},
            {'params': m.classifier.parameters(), 'lr': 1e-3}],
        wd=1e-4, epochs=30, sampler='effective', label_smoothing=0.0, freeze_bn=True,
        train_tf=tf_geometric(), eval_tf=tf_eval(BICUBIC))


BACKBONES = {'swin': spec_swin, 'convnext': spec_convnext, 'resnet': spec_resnet,
             'efficientnet': spec_efficientnet, 'densenet': spec_densenet}

# ── Feature-level fusion of the five cached backbones + patient metadata ─────
BRANCH_ORDER = ['swin', 'convnext', 'efficientnet', 'densenet', 'resnet']
LOC_MAP = {'unknown': 0, 'abdomen': 1, 'acral': 2, 'back': 3, 'chest': 4, 'ear': 5, 'face': 6,
           'foot': 7, 'genital': 8, 'hand': 9, 'lower extremity': 10, 'neck': 11, 'scalp': 12,
           'trunk': 13, 'upper extremity': 14}
SEX_MAP = {'unknown': 0, 'male': 1, 'female': 2}
FUSION_BATCH = 128
FEATURE_PREFIX = 'v2'   # or 'tta1'/'tta4'/'tta8', or a dict {branch: prefix} (10a/10b TTA features)


def _prefix(b):
    return FEATURE_PREFIX[b] if isinstance(FEATURE_PREFIX, dict) else FEATURE_PREFIX
FUSION_EPOCHS = 3 if SMOKE else 60
FUSION_PATIENCE = 2 if SMOKE else 15


def load_fusion_data():
    """Load cached features for all branches/splits and check row order against the CSVs."""
    dfs = load_split_csvs()
    data = {}
    for s in SPLITS:
        d = dfs[s]
        feats, probs = {}, {}
        for b in BRANCH_ORDER:
            ids = pd.read_csv(find_one(f'{_prefix(b)}_{b}_{s}_ids.csv'))
            assert len(ids) == len(d) and (ids['image_id'].values == d['image_id'].values).all(), \
                f'{b}/{s}: feature rows are not in the same order as {s}_v2.csv'
            feats[b] = torch.tensor(np.load(find_one(f'{_prefix(b)}_{b}_{s}.npy')), dtype=torch.float32)
            probs[b] = np.load(find_one(f'{_prefix(b)}_{b}_{s}_probs.npy'))
        loc = d['localization'].fillna('unknown').str.lower().map(LOC_MAP).fillna(0).astype(int)
        sex = d['sex'].fillna('unknown').str.lower().map(SEX_MAP).fillna(0).astype(int)
        data[s] = {
            'feats': {b: v.to(device) for b, v in feats.items()},
            'probs': probs,
            'loc': torch.tensor(loc.values, device=device),
            'sex': torch.tensor(sex.values, device=device),
            'age': torch.tensor(d['age_z'].fillna(0.0).values, dtype=torch.float32, device=device),
            'y': torch.tensor(d['label'].values, device=device),
            'ids': d['image_id'].values,
        }
    dims = {b: data['train']['feats'][b].shape[1] for b in BRANCH_ORDER}
    print(f'  feature dims ({FEATURE_PREFIX}):', dims)
    return data


class FusionNet(nn.Module):
    def __init__(self, dims, use_meta=True):
        super().__init__()
        self.branches = list(dims)
        self.norms = nn.ModuleDict({b: nn.LayerNorm(d) for b, d in dims.items()})
        self.proj = nn.ModuleDict()
        width = 0
        for b, d in dims.items():
            if b == 'resnet':                 # 448 -> 128 bottleneck, as in the paper
                self.proj[b] = nn.Sequential(nn.Linear(d, 128), nn.Tanh(), nn.Dropout(0.3))
                width += 128
            else:
                width += d
        self.use_meta = use_meta
        if use_meta:
            self.loc_emb, self.sex_emb = nn.Embedding(15, 16), nn.Embedding(3, 8)
            self.meta_mlp = nn.Sequential(nn.Linear(16 + 8 + 1, 128), nn.GELU(), nn.LayerNorm(128))
            width += 128
        self.in_dim = width
        self.head = nn.Sequential(
            nn.Linear(width, 1024), nn.LayerNorm(1024), nn.GELU(), nn.Dropout(0.4),
            nn.Linear(1024, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(256, 7))

    def forward(self, feats, loc, sex, age):
        parts = []
        for b in self.branches:
            z = self.norms[b](feats[b])
            parts.append(self.proj[b](z) if b in self.proj else z)
        if self.use_meta:
            parts.append(self.meta_mlp(torch.cat([self.loc_emb(loc), self.sex_emb(sex),
                                                  age.unsqueeze(1)], 1)))
        return self.head(torch.cat(parts, 1))


def focal_loss(logits, y, gamma=2.0):
    """Standard multiclass focal loss (Lin et al., 2017), gamma = 2."""
    ce = F.cross_entropy(logits, y, reduction='none')
    return ((1 - torch.exp(-ce)) ** gamma * ce).mean()


@torch.no_grad()
def fusion_probs(model, split, branches):
    model.eval()
    logits = model({b: split['feats'][b] for b in branches}, split['loc'], split['sex'], split['age'])
    return torch.softmax(logits.float(), 1).cpu().numpy()


def run_fusion(data, branches=BRANCH_ORDER, use_meta=True, sampler='effective', loss='focal',
               seed=42, verbose=True):
    seed_everything(seed)
    branches = list(branches)
    dims = {b: data['train']['feats'][b].shape[1] for b in branches}
    model = FusionNet(dims, use_meta).to(device)
    ema = ModelEMA(model, decay=0.999)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=FUSION_EPOCHS, eta_min=1e-6)
    loss_fn = focal_loss if loss == 'focal' else F.cross_entropy

    tr = data['train']
    y_np = tr['y'].cpu().numpy()
    n = len(y_np)
    steps = max(1, n // FUSION_BATCH)
    gen = torch.Generator().manual_seed(seed)
    w = torch.tensor(effective_number_weights(y_np)[y_np], dtype=torch.double)

    best_f1, best_epoch, best_state, bad = -1.0, 0, None, 0
    for epoch in range(1, FUSION_EPOCHS + 1):
        model.train()
        idx = (torch.multinomial(w, n, replacement=True, generator=gen) if sampler == 'effective'
               else torch.randperm(n, generator=gen)).to(device)
        tot = 0.0
        for k in range(steps):
            bi = idx[k * FUSION_BATCH:(k + 1) * FUSION_BATCH]
            logits = model({b: tr['feats'][b][bi] for b in branches},
                           tr['loc'][bi], tr['sex'][bi], tr['age'][bi])
            l = loss_fn(logits, tr['y'][bi])
            opt.zero_grad(set_to_none=True); l.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); ema.update(model)
            tot += l.item()
        sched.step()
        p = fusion_probs(ema.ema, data['val'], branches)
        f1 = f1_score(data['val']['y'].cpu().numpy(), p.argmax(1), average='macro', zero_division=0)
        mark = ''
        if f1 > best_f1:
            best_f1, best_epoch, bad, mark = f1, epoch, 0, ' *'
            best_state = {k: v.detach().clone() for k, v in ema.ema.state_dict().items()}
        else:
            bad += 1
        if verbose:
            print(f'  ep {epoch:02d} loss {tot / steps:.4f} val macroF1 {f1:.4f}{mark}')
        if bad >= FUSION_PATIENCE:
            break

    ema.ema.load_state_dict(best_state)
    out = {'branches': '+'.join(branches), 'use_meta': use_meta, 'sampler': sampler, 'loss': loss,
           'seed': seed, 'best_epoch': best_epoch, 'stopped_epoch': epoch, 'fused_dim': model.in_dim}
    probs = {}
    for s in ['val', 'test']:
        probs[s] = fusion_probs(ema.ema, data[s], branches)
        out[s] = metrics_from_preds(data[s]['y'].cpu().numpy(), probs[s].argmax(1), probs[s])
    return out, best_state, probs


def flat_row(r, name):
    """One table row: test metrics (and val macro-F1 for reference)."""
    t = r['test']
    return {'config': name, 'seed': r['seed'], 'best_epoch': r['best_epoch'],
            'test_acc': t['accuracy'], 'test_macro_f1': t['macro_f1'],
            'test_weighted_f1': t['weighted_f1'], 'test_bal_acc': t['balanced_acc'],
            'test_mel_recall': t['mel_recall'], 'test_minority_f1': t['minority_f1'],
            'test_macro_auc': t.get('macro_auc', np.nan), 'val_macro_f1': r['val']['macro_f1']}


def mean_sd(df, cols):
    g = df.groupby('config', sort=False)[cols]
    m, s = g.mean(), g.std(ddof=1).fillna(0.0)
    return m, s

# ── Robustness to phone-like image degradation: 4-backbone vs 2-backbone fusion ──
# Fusion heads (3 seeds each) are trained on the CLEAN cached features exactly as before, and the
# referral thresholds are chosen on CLEAN val. Only the TEST images are degraded, then pushed
# through the saved backbone checkpoints and both fusion heads. Nothing is re-trained or re-tuned
# on degraded data. Decision rule fixed in advance: prefer the 4-backbone model only if it loses
# clearly less (>= 1pp macro-F1 on average, or clearly better malignant sensitivity); else 2.
import io
from PIL import ImageFilter, ImageEnhance

FOUR = ['swin', 'convnext', 'densenet', 'resnet']
TWO = ['swin', 'convnext']
MODELS = {'4-backbone': FOUR, '2-backbone': TWO}
SEEDS = [42] if SMOKE else [42, 43, 44]
MAL_IDX = [CLASS_NAMES.index(c) for c in ['mel', 'bcc', 'akiec']]

CONDITIONS = [('clean', None)] + [(k, lv) for k in ['blur', 'jpeg', 'lowres', 'noise', 'light']
                                  for lv in ['mild', 'severe']]
if SMOKE:
    CONDITIONS = CONDITIONS[:3]


def corrupt(img, kind, level, idx):
    if kind == 'clean':
        return img
    if kind == 'blur':                                  # out of focus / hand shake
        return img.filter(ImageFilter.GaussianBlur({'mild': 2, 'severe': 4}[level]))
    if kind == 'jpeg':                                  # messaging-app / low-storage compression
        buf = io.BytesIO()
        img.save(buf, 'JPEG', quality={'mild': 50, 'severe': 20}[level])
        buf.seek(0)
        return Image.open(buf).convert('RGB')
    if kind == 'lowres':                                # low-resolution camera / taken from far
        w, h = img.size
        f = {'mild': 3, 'severe': 6}[level]
        return img.resize((w // f, h // f), Image.BILINEAR).resize((w, h), Image.BILINEAR)
    if kind == 'noise':                                 # low light / cheap sensor
        a = np.asarray(img, np.float32)
        a = a + np.random.default_rng(idx).normal(0, {'mild': 10, 'severe': 25}[level], a.shape)
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if kind == 'light':                                 # dim indoor bulb: darker, flatter, warmer
        b, c, r, bl = {'mild': (0.75, 0.85, 1.08, 0.90), 'severe': (0.55, 0.70, 1.18, 0.78)}[level]
        img = ImageEnhance.Contrast(ImageEnhance.Brightness(img).enhance(b)).enhance(c)
        a = np.asarray(img, np.float32).copy()
        a[..., 0] *= r; a[..., 2] *= bl
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    raise ValueError(kind)


class CorruptDS(ImageDS):
    def __init__(self, df, img_map, tf, kind, level):
        super().__init__(df, img_map, tf)
        self.kind, self.level = kind, level

    def __getitem__(self, i):
        img = Image.open(self.img_map[self.ids[i]]).convert('RGB')
        return self.tf(corrupt(img, self.kind, self.level, i)), self.y[i]


def cond_name(kind, level):
    return kind if level is None else f'{kind}-{level}'


# ── 1. fusion heads on clean features; referral thresholds on clean val ──
BRANCH_ORDER = FOUR
FEATURE_PREFIX = 'v2'
data = load_fusion_data()
yv, yt = data['val']['y'].cpu().numpy(), data['test']['y'].cpu().numpy()
dims = {b: data['train']['feats'][b].shape[1] for b in FOUR}
heads, thr = {}, {}
for name, br in MODELS.items():
    heads[name], pv = [], []
    for sd in SEEDS:
        r, state, probs = run_fusion(data, branches=br, seed=sd, verbose=False)
        h = FusionNet({b: dims[b] for b in br}).to(device)
        h.load_state_dict(state); h.eval()
        heads[name].append(h); pv.append(probs['val'])
    mv = np.mean(pv, 0)[:, MAL_IDX].sum(1)
    pos = np.isin(yv, MAL_IDX)
    thr[name] = {}
    for target in [0.90, 0.95]:
        thr[name][target] = next((float(t) for t in np.round(np.arange(0.99, 0.0, -0.005), 3)
                                  if (mv[pos] >= t).mean() >= target), 0.0)
    print(f'  {name}: {len(heads[name])} heads trained | referral thresholds from clean val: {thr[name]}')

# ── 2. degraded test features from the saved backbone checkpoints ──
dfs = load_split_csvs()
img_map = build_image_map()
test_feats = {cond_name(k, lv): {} for k, lv in CONDITIONS}
for b in FOUR:
    spec = BACKBONES[b]()
    model = spec['build']().to(device)
    model.load_state_dict(torch.load(find_one(f'v2_{b}_best.pth'), map_location=device))
    t0 = time.time()
    for kind, level in CONDITIONS:
        loader = DataLoader(CorruptDS(dfs['test'], img_map, spec['eval_tf'], kind, level), 32,
                            shuffle=False, num_workers=WORKERS, pin_memory=True)
        _, ys, feats = predict(model, spec, loader, want_feats=True)
        assert (ys == yt).all()
        test_feats[cond_name(kind, level)][b] = torch.tensor(feats, dtype=torch.float32, device=device)
        if kind == 'clean':     # must reproduce the cached v2 test features
            diff = (test_feats['clean'][b] - data['test']['feats'][b]).abs().max().item()
            print(f'  {b}: clean test features vs cached v2: max |diff| {diff:.4f}')
    print(f'  {b}: {len(CONDITIONS)} conditions extracted ({time.time() - t0:.0f}s)')
    del model; gc.collect(); torch.cuda.empty_cache()

# ── 3. evaluate both models under every condition ──
rows = []
for kind, level in CONDITIONS:
    cn = cond_name(kind, level)
    split = dict(data['test']); split['feats'] = test_feats[cn]
    for name, br in MODELS.items():
        p = np.mean([fusion_probs(h, split, br) for h in heads[name]], 0)
        m = metrics_from_preds(yt, p.argmax(1), p)
        mal = p[:, MAL_IDX].sum(1); pos = np.isin(yt, MAL_IDX)
        row = {'condition': cn, 'model': name, 'accuracy': m['accuracy'], 'macro_f1': m['macro_f1'],
               'mel_recall': m['mel_recall'], 'mal_auc': roc_auc_score(pos, mal)}
        for target in [0.90, 0.95]:
            flag = mal >= thr[name][target]
            row[f'sens@{target:.2f}'] = flag[pos].mean()
            row[f'spec@{target:.2f}'] = (~flag[~pos]).mean()
        rows.append(row)

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, 'v3_robustness.csv'), index=False)
show = ['accuracy', 'macro_f1', 'mel_recall', 'mal_auc', 'sens@0.95', 'spec@0.95']
print('\n' + '=' * 110)
print('TEST under phone-like degradation (seed ensemble of 3 heads; thresholds from CLEAN val)')
print('=' * 110)
wide = res.pivot(index='condition', columns='model', values=show)
wide = wide.reindex([cond_name(k, lv) for k, lv in CONDITIONS])
print(wide.to_string(float_format=lambda v: f'{v:.4f}'))

print('\nAverage drop vs clean over all degraded conditions (negative = worse):')
clean = res[res.condition == 'clean'].set_index('model')[show]
deg = res[res.condition != 'clean'].groupby('model')[show].mean()
drop = (deg - clean).round(4)
print(drop.to_string())
drop.to_csv(os.path.join(OUT, 'v3_robustness_drop.csv'))

d4, d2 = drop.loc['4-backbone'], drop.loc['2-backbone']
gain_f1 = d4['macro_f1'] - d2['macro_f1']
gain_sens = d4['sens@0.95'] - d2['sens@0.95']
print(f'\n4-backbone minus 2-backbone (average degraded drop): macro-F1 {gain_f1:+.4f}, '
      f'malignant sensitivity@0.95 {gain_sens:+.4f}')
choice = '4-backbone' if (gain_f1 >= 0.01 or gain_sens >= 0.02) else '2-backbone'
print(f'Pre-registered rule -> choose {choice}')
