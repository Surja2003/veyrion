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

# ── Test-time augmentation: re-extract features from the saved best checkpoints ──
# Each image is decoded once (same eval transform as v2) and passed through the network in the
# 8 dihedral views (4 quarter turns x optional horizontal flip). Three averages are saved from
# the same pass, so the choice can be made later on val_v2 without re-running anything:
#   tta1 = identity view only (identical to the v2 features)
#   tta4 = identity, h-flip, v-flip, 180° (the flips every backbone saw in training)
#   tta8 = all 8 views (adds 90°/270° turns, which only DenseNet saw in training)
# Train, val and test all get the same treatment. No weights are trained here.
VIEWS = [(k, f) for f in (False, True) for k in range(4)]       # (quarter turns, hflip)
VIEW_SETS = {'tta1': [(0, False)],
             'tta4': [(0, False), (2, False), (0, True), (2, True)],
             'tta8': VIEWS}
if SMOKE:
    VIEWS = VIEWS[:2]
    VIEW_SETS = {'tta1': [(0, False)], 'tta8': VIEWS}


def view(x, k, flip):
    if flip:
        x = torch.flip(x, dims=[3])
    return torch.rot90(x, k, dims=[2, 3]) if k else x


@torch.no_grad()
def predict_tta(model, spec, loader):
    model.eval()
    out = {n: {'f': [], 'p': []} for n in VIEW_SETS}
    ys = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        per_view = {}
        for k, flip in VIEWS:
            with torch.autocast(device.type, enabled=USE_AMP):
                f = spec['feats'](model, view(x, k, flip))
                p = torch.softmax(spec['head'](model, f).float(), 1)
            per_view[(k, flip)] = (f.float(), p)
        for n, vs in VIEW_SETS.items():
            out[n]['f'].append(torch.stack([per_view[v][0] for v in vs]).mean(0).cpu())
            out[n]['p'].append(torch.stack([per_view[v][1] for v in vs]).mean(0).cpu())
        ys.append(y)
    res = {n: (torch.cat(d['p']).numpy(), torch.cat(d['f']).numpy()) for n, d in out.items()}
    return res, torch.cat(ys).numpy()


def run_tta(name):
    spec = BACKBONES[name]()
    print('=' * 70 + f'\nTTA {name.upper()} | {len(VIEWS)} views -> {list(VIEW_SETS)} | img={IMG_SIZE}\n'
          + '=' * 70)
    dfs = load_split_csvs()
    img_map = build_image_map()
    model = spec['build']().to(device)
    model.load_state_dict(torch.load(find_one(f'v2_{name}_best.pth'), map_location=device))
    t0 = time.time()
    for s in SPLITS:
        loader = DataLoader(ImageDS(dfs[s], img_map, spec['eval_tf']), 32, shuffle=False,
                            num_workers=WORKERS, pin_memory=True)
        res, ys = predict_tta(model, spec, loader)
        assert (ys == dfs[s]['label'].values).all(), f'label order mismatch in {s}'
        for n, (probs, feats) in res.items():
            np.save(os.path.join(OUT, f'{n}_{name}_{s}.npy'), feats.astype(np.float32))
            np.save(os.path.join(OUT, f'{n}_{name}_{s}_probs.npy'), probs.astype(np.float32))
            dfs[s][['image_id', 'label']].to_csv(os.path.join(OUT, f'{n}_{name}_{s}_ids.csv'), index=False)
        try:      # sanity check: the identity view must reproduce the v2 probabilities
            old = np.load(find_one(f'v2_{name}_{s}_probs.npy'))
            check = f'| identity vs v2 probs: max |diff| {np.abs(old - res["tta1"][0]).max():.4f}'
        except FileNotFoundError:
            check = ''
        print(f'  {s:5s}: {list(res)} saved ({time.time() - t0:.0f}s) {check}')
        if s != 'train':
            for n, (probs, _) in res.items():
                print(f'    {n}  {short(metrics_from_preds(ys, probs.argmax(1), probs))}')
    del model; gc.collect(); torch.cuda.empty_cache()

run_tta('convnext')
run_tta('resnet')
