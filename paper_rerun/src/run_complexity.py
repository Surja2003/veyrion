# ── Model complexity, latency and training hyper-parameters (no data, no checkpoints needed) ──
# Weights are left random: parameter counts, FLOPs and latency do not depend on their values.
# Latency is measured for one image (batch 1) at 448x448:
#   * GPU (Kaggle T4, fp16 autocast)     ~ a server with a GPU
#   * CPU, 4 threads and 1 thread (fp32)  ~ a CPU-only server (e.g. a free Hugging Face Space);
#                                           also a rough upper bound for running on a phone CPU.
# A real phone figure needs the exported model timed on the phone itself; these are proxies.
from torch.utils.flop_counter import FlopCounterMode


def _w(weights):            # override: build architectures without downloading ImageNet weights
    return None


FOUR = ['swin', 'convnext', 'densenet', 'resnet']
N_GPU, N_CPU = (5, 2) if SMOKE else (50, 10)
SIZE = IMG_SIZE


def bench(fn, n, warm=3, cuda=False):
    for _ in range(warm):
        fn()
    if cuda:
        torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        t = time.perf_counter(); fn()
        if cuda:
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1000)
    return float(np.median(ts))


def gflops(fn):
    with FlopCounterMode(display=False) as fc:
        fn()
    return fc.get_total_flops() / 1e9


# ── 1. hyper-parameters actually used (read from the training specs) ──
hp = []
for b in ['efficientnet'] + FOUR:
    spec = BACKBONES[b]()
    m = spec['build']()
    lrs = sorted({g['lr'] for g in spec['param_groups'](m)})
    hp.append({'model': b, 'optimizer': 'AdamW', 'learning_rates': ', '.join(f'{v:g}' for v in lrs),
               'weight_decay': spec['wd'], 'epochs': spec['epochs'], 'sampler': spec['sampler'],
               'label_smoothing': spec['label_smoothing'], 'bn_frozen': spec['freeze_bn'],
               'img': SIZE, 'batch': f'{BATCH}x{ACC_STEPS} accum = {BATCH * ACC_STEPS}',
               'schedule': '2-epoch linear warm-up + cosine', 'ema': '0.999, warm-up, BN buffers copied',
               'selection': 'val_v2 macro-F1 (EMA)'})
    del m
hp.append({'model': 'fusion head', 'optimizer': 'AdamW', 'learning_rates': '0.001', 'weight_decay': 1e-4,
           'epochs': f'{FUSION_EPOCHS} (early stop, patience {FUSION_PATIENCE})', 'sampler': 'effective-number',
           'label_smoothing': 0.0, 'bn_frozen': '-', 'img': 'cached features', 'batch': FUSION_BATCH,
           'schedule': 'cosine', 'ema': '0.999, warm-up', 'selection': 'val_v2 macro-F1; focal loss γ=2'})
hp = pd.DataFrame(hp)
hp.to_csv(os.path.join(OUT, 'v3_hyperparams.csv'), index=False)
print('=' * 100 + '\nTRAINING HYPER-PARAMETERS\n' + '=' * 100)
print(hp.drop(columns=['schedule', 'ema']).to_string(index=False))
print('\nAll backbones: schedule = 2-epoch linear warm-up + cosine; EMA 0.999 with warm-up, BN buffers copied.')

# ── 2. per-backbone complexity and latency ──
x_gpu = torch.randn(1, 3, SIZE, SIZE, device=device)
x_cpu = torch.randn(1, 3, SIZE, SIZE)
rows, dims = [], {}
for b in FOUR:
    spec = BACKBONES[b]()
    m = spec['build']().eval()
    n_par = sum(p.numel() for p in m.parameters())
    with torch.no_grad():
        dims[b] = spec['feats'](m, x_cpu).shape[1]
        g = gflops(lambda: spec['feats'](m, x_cpu))
        r = {'component': b, 'params_M': n_par / 1e6, 'size_fp32_MB': n_par * 4 / 2**20,
             'size_fp16_MB': n_par * 2 / 2**20, 'GFLOPs': g, 'feature_dim': dims[b]}
        if device.type == 'cuda':
            mg = m.to(device)
            def run_gpu():
                with torch.autocast('cuda', enabled=USE_AMP):
                    spec['feats'](mg, x_gpu)
            r['gpu_ms'] = bench(run_gpu, N_GPU, cuda=True)
            m = mg.cpu()
        for th in [4, 1]:
            torch.set_num_threads(th)
            r[f'cpu{th}t_ms'] = bench(lambda: spec['feats'](m, x_cpu), N_CPU if th == 4 else max(3, N_CPU // 3), warm=1)
        torch.set_num_threads(os.cpu_count() or 4)
    rows.append(r)
    print(f'  {b:9s} done: {r}')
    del m; gc.collect(); torch.cuda.empty_cache()

# ── 3. fusion heads (4-backbone = final model, 2-backbone = ablation) ──
for name, br in [('fusion head (4b)', FOUR), ('fusion head (2b)', ['swin', 'convnext'])]:
    h = FusionNet({b: dims[b] for b in br}).eval()
    n_par = sum(p.numel() for p in h.parameters())
    f = {b: torch.randn(1, dims[b]) for b in br}
    meta = (torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long), torch.zeros(1))
    with torch.no_grad():
        r = {'component': name, 'params_M': n_par / 1e6, 'size_fp32_MB': n_par * 4 / 2**20,
             'size_fp16_MB': n_par * 2 / 2**20, 'GFLOPs': gflops(lambda: h(f, *meta)), 'feature_dim': h.in_dim}
        if device.type == 'cuda':
            hg = h.to(device); fg = {b: v.to(device) for b, v in f.items()}
            mg = tuple(t.to(device) for t in meta)
            r['gpu_ms'] = bench(lambda: hg(fg, *mg), N_GPU, cuda=True)
            h = hg.cpu()
        for th in [4, 1]:
            torch.set_num_threads(th)
            r[f'cpu{th}t_ms'] = bench(lambda: h(f, *meta), 50)
        torch.set_num_threads(os.cpu_count() or 4)
    rows.append(r)

# ── 4. preprocessing (decode-sized image -> 448 tensor) ──
from PIL import Image as _Img
img = _Img.fromarray(np.random.randint(0, 255, (450, 600, 3), dtype=np.uint8))
tf = tf_eval()
rows.append({'component': 'preprocess (resize+normalize)', 'params_M': 0, 'size_fp32_MB': 0,
             'size_fp16_MB': 0, 'GFLOPs': 0, 'feature_dim': None,
             'gpu_ms': None, 'cpu4t_ms': bench(lambda: tf(img), 30), 'cpu1t_ms': None})

comp = pd.DataFrame(rows)
num = [c for c in ['params_M', 'size_fp32_MB', 'size_fp16_MB', 'GFLOPs', 'gpu_ms', 'cpu4t_ms', 'cpu1t_ms']
       if c in comp.columns]


def total(name, parts):
    sub = comp[comp.component.isin(parts)]
    return {'component': name, **{c: sub[c].sum(min_count=1) for c in num}, 'feature_dim': None}


pre = 'preprocess (resize+normalize)'
comp = pd.concat([comp, pd.DataFrame([
    total('TOTAL 4-backbone pipeline (final model, 1 seed head)', FOUR + ['fusion head (4b)', pre]),
    total('TOTAL 2-backbone pipeline (Swin+ConvNeXt)', ['swin', 'convnext', 'fusion head (2b)', pre])])],
    ignore_index=True)
comp.to_csv(os.path.join(OUT, 'v3_complexity.csv'), index=False)
print('\n' + '=' * 100 + f'\nCOMPLEXITY AND LATENCY — one image, {SIZE}x{SIZE}, median of repeated runs\n' + '=' * 100)
print(comp.to_string(index=False, float_format=lambda v: f'{v:.2f}'))
print('\nNotes: GFLOPs count multiply and add separately (GMACs = GFLOPs / 2). The 3-seed ensemble only '
      'repeats the fusion head, so its extra cost is negligible. Backbones run one after another here; '
      'on a GPU server they can be batched. CPU 1-thread is a pessimistic proxy for a phone CPU; the '
      'app currently sends the photo to a server, so phone-side time is mostly upload time.')
