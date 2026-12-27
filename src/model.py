import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def ste(w, q):
    return w + (q - w).detach()


def quant_absmean(w):
    """BitNet b1.58 absmean quantization: scale = mean|w|, weights rounded to {-1, 0, +1} * scale."""
    g = w.abs().mean().clamp_min(1e-5)
    return g * torch.clamp(torch.round(w / g), -1, 1)


class QConv(nn.Conv2d):
    """Conv with optional absmean-ternary weights (straight-through) and an optional fixed binary mask (pruning)."""

    def __init__(self, *a, quant=None, **k):
        super().__init__(*a, **k)
        self.quant = quant
        self.register_buffer("mask", torch.ones_like(self.weight))

    def forward(self, x):
        w = self.weight * self.mask
        if self.quant is not None:
            w = ste(w, self.quant(w.float()).to(w.dtype))
        return self._conv_forward(x, w, self.bias)


class QLinear(nn.Linear):
    def __init__(self, *a, quant=None, **k):
        super().__init__(*a, **k)
        self.quant = quant
        self.register_buffer("mask", torch.ones_like(self.weight))

    def forward(self, x):
        w = self.weight * self.mask
        if self.quant is not None:
            w = ste(w, self.quant(w.float()).to(w.dtype))
        return F.linear(x, w, self.bias)


# arm -> (kind, width multiplier, bits per kept weight for pruned arms, budget in bits per original weight); 1.585 bits = log2(3) per ternary weight
LOG2_3 = math.log2(3)
W300 = math.sqrt(3.0 / LOG2_3)           # width multiplier whose ternary network has about 3 bits per original weight
ARMS = {
    "dense":         ("fp", 1.0, 16, None),
    "tern158":       ("tern", 1.0, None, LOG2_3),
    "tern300":       ("tern", W300, None, 3.0),
    "prune8_158":    ("prune", 1.0, 8, LOG2_3),
    "prune16_158":   ("prune", 1.0, 16, LOG2_3),
    "prune8_300":    ("prune", 1.0, 8, 3.0),
    "prune16_300":   ("prune", 1.0, 16, 3.0),
}


def entropy(f):
    return -(f * math.log2(f) + (1 - f) * math.log2(1 - f))


def keep_fraction(budget, bits):
    """Fraction f of the original weights kept so that bits*f + H(f) = budget bits per original weight (H(f): entropy-coded position of the kept weights)."""
    lo, hi = 1e-6, 0.5
    for _ in range(80):
        mid = (lo + hi) / 2
        if bits * mid + entropy(mid) < budget:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


class Net(nn.Module):
    """CNN of E000007 (conv 64-64-128-128, 2-layer head of width 256, classifier). Every layer except the first conv and the classifier is 'prunable' (ternary in the tern arms,
    masked in the prune arms). `wm` scales every width (the tern300 arm)."""

    def __init__(self, arm, init_mult=1.0):
        super().__init__()
        kind, wm, _, _ = ARMS[arm]
        q = quant_absmean if kind == "tern" else None
        c = lambda n: int(round(n * wm))
        def block(cin, cout, pool, quant):
            L = [QConv(cin, cout, 3, padding=1, bias=False, quant=quant), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
            return L + ([nn.MaxPool2d(2)] if pool else [])
        self.trunk = nn.Sequential(*block(3, c(64), False, None), *block(c(64), c(64), True, q),
                                   *block(c(64), c(128), True, q), *block(c(128), c(128), True, q),
                                   nn.AdaptiveAvgPool2d(1), nn.Flatten())
        w = c(256)
        self.head = nn.Sequential(QLinear(c(128), w, quant=q), nn.BatchNorm1d(w), nn.ReLU(inplace=True),
                                  QLinear(w, w, quant=q), nn.BatchNorm1d(w), nn.ReLU(inplace=True))
        self.classifier = nn.Linear(w, 10)
        for m in self.head:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=init_mult / math.sqrt(m.in_features)); nn.init.zeros_(m.bias)

    def prunable(self):
        return [m for m in self.modules() if isinstance(m, QLinear) or (isinstance(m, QConv) and m.in_channels != 3)]

    def set_keep(self, keep):
        """Layer-wise magnitude pruning: in every prunable layer keep the `keep` fraction of the currently kept weights with the largest magnitude (masks only shrink)."""
        for m in self.prunable():
            n = m.weight.numel()
            k = max(1, int(round(keep * n)))
            score = (m.weight.detach().abs() * m.mask).flatten()
            thr = torch.topk(score, k).values[-1]
            m.mask.copy_((score >= thr).float().view_as(m.mask) * m.mask)

    def counts(self):
        """(prunable weights, kept prunable weights, other parameters)."""
        pr = self.prunable()
        n = sum(m.weight.numel() for m in pr)
        kept = int(sum(m.mask.sum().item() for m in pr))
        other = sum(p.numel() for p in self.parameters()) - n
        return n, kept, other

    def forward(self, x):
        return self.classifier(self.head(self.trunk(x)))
