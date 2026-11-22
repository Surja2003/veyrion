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
