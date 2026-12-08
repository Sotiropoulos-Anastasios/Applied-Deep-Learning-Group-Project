"""Explainability for the PSD models.

1. Data-only check (no model): group-average spectra and the theta/alpha ratio per
   subject. Known EEG finding in AD: "slowing", i.e. more theta (4-8 Hz) and less alpha
   (8-13 Hz). If our features show it, they are physiologically sensible.
2. Attention weights of PSDAttnCNN: which electrodes the model relied on, per class.
3. Integrated Gradients (Sundararajan et al., 2017): which (electrode, frequency) inputs
   pushed the prediction towards the true class. Attribution of input i is
       IG_i = (x_i - x'_i) * mean over a in (0,1] of  dF_c(x' + a (x - x')) / dx_i
   with baseline x' = 0 in standardized units, i.e. the average training spectrum.
   So IG answers: "compared to an average person, which parts of THIS spectrum moved the
   score of class c?". The attributions sum (approximately) to F_c(x) - F_c(x').
"""
import numpy as np
import torch
from scipy import stats

BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}


def band_power_ratio(X, freqs, num=("theta",), den=("alpha",)):
    """theta/alpha power ratio per block from log10 PSD [n, C, F] (averaged over channels)."""
    p = 10 ** X
    def band(names):
        m = np.zeros_like(freqs, dtype=bool)
        for n in names:
            lo, hi = BANDS[n]; m |= (freqs >= lo) & (freqs < hi)
        return p[:, :, m].sum(-1)
    return (band(num) / band(den)).mean(1)


def subject_theta_alpha(data):
    r = band_power_ratio(data["X"], data["freqs"])
    uid = np.unique(data["id"])
    ratio = np.array([r[data["id"] == u].mean() for u in uid])
    lab = np.array([data["label"][data["id"] == u][0] for u in uid])
    kw = stats.kruskal(*[ratio[lab == c] for c in range(3)])
    return uid, ratio, lab, kw


def integrated_gradients(model, x, target, steps=32):
    """x: [N, C, F] standardized float32 numpy; target: [N] class index. Returns [N, C, F]."""
    model.eval()
    xt = torch.from_numpy(x)
    base = torch.zeros_like(xt)
    total = torch.zeros_like(xt)
    tgt = torch.as_tensor(target).long()
    for a in (torch.arange(1, steps + 1) / steps):
        xi = (base + a * (xt - base)).requires_grad_(True)
        out = model(xi)
        sel = out.gather(1, tgt[:, None]).sum()
        grad, = torch.autograd.grad(sel, xi)
        total += grad
    return ((xt - base) * total / steps).numpy()


@torch.no_grad()
def attention_weights(model, x):
    model.eval()
    model(torch.from_numpy(x))
    return model.last_attention.numpy()


def band_sum(attr, freqs):
    """[N, C, F] -> dict band -> [N, C] (sum of attribution inside each band)."""
    return {b: attr[:, :, (freqs >= lo) & (freqs < hi)].sum(-1) for b, (lo, hi) in BANDS.items()}
