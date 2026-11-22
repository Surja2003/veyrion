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
