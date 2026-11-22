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
