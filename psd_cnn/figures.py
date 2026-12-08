"""Figures and tables for the report / slides. Run after run_experiments:
    python -m psd_cnn.figures
"""
import argparse
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import torch

from .explain import BANDS, attention_weights, band_sum, integrated_gradients, subject_theta_alpha
from .models import PSDAttnCNN
from .splits import roles_for_fold
from .train import select_task

CLASS_NAMES = ["AD", "FTD", "Control"]
COLORS = {"AD": "#c0392b", "FTD": "#2471a3", "Control": "#7f8c8d"}


def montage_info(channels):
    info = mne.create_info(list(channels), 128.0, "eeg")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        info.set_montage(mne.channels.make_standard_montage("standard_1020"))
    return info


def fig_group_spectra(data, out):
    f, X, lab, ids = data["freqs"], data["X"], data["label"], data["id"]
    uid, ratio, slab, kw = subject_theta_alpha(data)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw=dict(width_ratios=[2.2, 1]))
    for c, n in enumerate(CLASS_NAMES):
        # relative log-power: subtract each block's mean so groups are comparable in shape
        rel = X[lab == c] - X[lab == c].mean(2, keepdims=True)
        subj = np.stack([rel[ids[lab == c] == u].mean((0, 1)) for u in np.unique(ids[lab == c])])
        m, se = subj.mean(0), subj.std(0) / np.sqrt(len(subj))
        ax[0].plot(f, m, color=COLORS[n], label=f"{n} (n={len(subj)})")
        ax[0].fill_between(f, m - se, m + se, color=COLORS[n], alpha=0.2)
    for b, (lo, hi) in BANDS.items():
        if b in ("theta", "alpha"):
            ax[0].axvspan(lo, hi, color="#f4d03f" if b == "theta" else "#abebc6", alpha=0.3, lw=0)
            ax[0].text((lo + hi) / 2, ax[0].get_ylim()[1], b, ha="center", va="bottom", fontsize=8)
    ax[0].set(xlabel="Frequency (Hz)", ylabel="Relative log10 power", xlim=(0.5, 30),
              title="Group-average spectrum (all electrodes)")
    ax[0].legend(frameon=False, fontsize=8)
    ax[1].boxplot([ratio[slab == c] for c in range(3)], showfliers=False)
    ax[1].set_xticks([1, 2, 3], CLASS_NAMES)
    for c in range(3):
        ax[1].scatter(np.full((slab == c).sum(), c + 1) + np.random.uniform(-.12, .12, (slab == c).sum()),
                      ratio[slab == c], s=8, color=COLORS[CLASS_NAMES[c]], alpha=.7)
    ax[1].set(yscale="log", ylabel="theta / alpha power", title=f"Kruskal-Wallis p = {kw.pvalue:.1e}")
    fig.tight_layout(); fig.savefig(out / "fig1_group_spectra.png", dpi=200); plt.close(fig)
    return dict(kruskal_H=float(kw.statistic), kruskal_p=float(kw.pvalue),
                median_theta_alpha={n: float(np.median(ratio[slab == c])) for c, n in enumerate(CLASS_NAMES)})


def fig_confusion(res, out):
    fig, axes = plt.subplots(1, len(res), figsize=(3.3 * len(res), 3.1))
    for ax, (title, s) in zip(np.atleast_1d(axes), res.items()):
        cm = np.array(s["seed_ensemble"]["confusion"]); names = s["classes"]
        ax.imshow(cm, cmap="Blues")
        for i in range(len(cm)):
            for j in range(len(cm)):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set(xticks=range(len(names)), yticks=range(len(names)), xticklabels=names, yticklabels=names,
               xlabel="Predicted", ylabel="True",
               title=f"{title}\nacc {s['seed_ensemble']['accuracy']:.2f}, bal. acc {s['seed_ensemble']['balanced_accuracy']:.2f}")
    fig.tight_layout(); fig.savefig(out / "fig2_confusion.png", dpi=200); plt.close(fig)


def collect_explanations(data, split, models_path, cfg):
    """Attention and IG for every test subject, using the model of the fold where it was tested."""
    X, y, ids, names = select_task(data, "3class")
    if cfg.get("relative"):
        X = X - X.mean(axis=2, keepdims=True)
    saved = torch.load(models_path, weights_only=False)
    att, ig, subj_y, subj_pred = {}, {}, {}, {}
    for key, (state, (mu, sd)) in saved.items():
        seed, k = map(int, key.split("_"))
        role = roles_for_fold(split, k).reindex(ids).values
        te = role == "test"
        model = PSDAttnCNN(n_channels=X.shape[1], n_classes=3); model.load_state_dict(state); model.eval()
        xte = ((X[te] - mu) / sd).astype(np.float32)
        a = attention_weights(model, xte)
        with torch.no_grad():
            p = torch.softmax(model(torch.from_numpy(xte)), 1).numpy()
        g = integrated_gradients(model, xte, y[te])
        for u in np.unique(ids[te]):
            m = ids[te] == u
            att.setdefault(u, []).append(a[m].mean(0)); ig.setdefault(u, []).append(g[m].mean(0))
            subj_y[u] = y[te][m][0]; subj_pred.setdefault(u, []).append(p[m].mean(0))
    uid = np.array(sorted(att))
    A = np.stack([np.mean(att[u], 0) for u in uid])
    G = np.stack([np.mean(ig[u], 0) for u in uid])
    Y = np.array([subj_y[u] for u in uid]); P = np.array([np.mean(subj_pred[u], 0).argmax() for u in uid])
    return uid, A, G, Y, P


def fig_attention(A, Y, channels, out):
    """Attention minus the uniform weight 1/19: red = used more than average, blue = less."""
    info = montage_info(channels)
    D = A - 1.0 / A.shape[1]
    vmax = np.abs(np.stack([D[Y == c].mean(0) for c in range(3)])).max()
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
    for c, ax in enumerate(axes):
        im, _ = mne.viz.plot_topomap(D[Y == c].mean(0), info, axes=ax, show=False, cmap="RdBu_r",
                                     vlim=(-vmax, vmax), names=list(channels) if c == 0 else None)
        ax.set_title(f"{CLASS_NAMES[c]} (n={(Y == c).sum()})")
    fig.colorbar(im, ax=axes, shrink=0.7, label="attention - 1/19")
    fig.suptitle(f"Electrode attention vs uniform (max deviation {vmax:.4f}; uniform = 0.0526)")
    fig.savefig(out / "fig3_attention_topomaps.png", dpi=200, bbox_inches="tight"); plt.close(fig)


def fig_ig(G, Y, P, freqs, channels, out):
    info = montage_info(channels)
    ok = Y == P
    fig = plt.figure(figsize=(11, 3.4))
    ax = fig.add_axes([0.05, 0.15, 0.38, 0.72])
    for c, n in enumerate(CLASS_NAMES):
        m = ok & (Y == c)
        ax.plot(freqs, G[m].sum(1).mean(0), color=COLORS[n], label=f"{n} (correct, n={m.sum()})")
    ax.axhline(0, color="k", lw=0.5)
    for b in ("theta", "alpha"):
        lo, hi = BANDS[b]; ax.axvspan(lo, hi, color="#f4d03f" if b == "theta" else "#abebc6", alpha=0.3, lw=0)
    ax.set(xlim=(0.5, 30), xlabel="Frequency (Hz)", ylabel="IG attribution to true class",
           title="Which frequencies drive the decision")
    ax.legend(frameon=False, fontsize=7)
    bands = band_sum(G, freqs)
    vmax = max(np.abs(bands[b][ok & (Y == c)].mean(0)).max() for b in ("theta", "alpha") for c in range(3))
    for i, (c, b) in enumerate([(0, "theta"), (0, "alpha"), (1, "theta"), (1, "alpha")]):
        axt = fig.add_axes([0.47 + i * 0.125, 0.2, 0.12, 0.6])
        mne.viz.plot_topomap(bands[b][ok & (Y == c)].mean(0), info, axes=axt, show=False,
                             cmap="RdBu_r", vlim=(-vmax, vmax))
        axt.set_title(f"{CLASS_NAMES[c]}: {b}", fontsize=9)
    fig.savefig(out / "fig4_integrated_gradients.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    return {CLASS_NAMES[c]: {b: float(bands[b][ok & (Y == c)].sum(1).mean()) for b in BANDS} for c in range(3)}


def results_table(res_dir):
    rows = []
    for p in sorted(Path(res_dir).glob("*_summary.json")):
        s = json.loads(p.read_text())
        rows.append(dict(experiment=p.name.replace("_summary.json", ""), task=s["task"], model=s["model"],
                         parameters=s["n_parameters"], seeds=len(s["seeds"]),
                         accuracy=f"{s['mean_over_seeds']['accuracy']:.3f} ± {s['std_over_seeds']['accuracy']:.3f}",
                         balanced_accuracy=f"{s['mean_over_seeds']['balanced_accuracy']:.3f} ± {s['std_over_seeds']['balanced_accuracy']:.3f}",
                         macro_f1=f"{s['mean_over_seeds']['macro_f1']:.3f} ± {s['std_over_seeds']['macro_f1']:.3f}",
                         ensemble_accuracy=round(s["seed_ensemble"]["accuracy"], 3),
                         ensemble_balanced_accuracy=round(s["seed_ensemble"]["balanced_accuracy"], 3)))
    t = pd.DataFrame(rows); t.to_csv(Path(res_dir) / "results_table.csv", index=False)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="psd_cache/ahepa_psd_120s.npz")
    ap.add_argument("--split", default="splits/ahepa_subject_5fold.csv")
    ap.add_argument("--res", default="results/psd")
    a = ap.parse_args()
    out = Path(a.res); data = dict(np.load(a.features)); split = pd.read_csv(a.split)
    facts = {"group_spectra": fig_group_spectra(data, out)}
    summ = {n: json.loads((out / f"{n}_summary.json").read_text())
            for n in ["attn1d_3class", "logreg_3class"] if (out / f"{n}_summary.json").exists()}
    if summ:
        fig_confusion({"Attention 1D CNN" if "attn" in k else "Log. regression": v for k, v in summ.items()}, out)
    if (out / "attn1d_3class_models.pt").exists():
        cfg = summ["attn1d_3class"]["cfg"]
        uid, A, G, Y, P = collect_explanations(data, split, out / "attn1d_3class_models.pt", cfg)
        fig_attention(A, Y, data["channels"], out)
        facts["ig_band_attribution"] = fig_ig(G, Y, P, data["freqs"], data["channels"], out)
        facts["mean_attention"] = {CLASS_NAMES[c]: dict(zip(map(str, data["channels"]), A[Y == c].mean(0).round(4).tolist()))
                                   for c in range(3)}
    print(results_table(out).to_string(index=False))
    (out / "explainability_facts.json").write_text(json.dumps(facts, indent=1))


if __name__ == "__main__":
    main()
