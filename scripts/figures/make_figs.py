"""Figures of the paper. Reads only files under data/: results/llada (LLaDA scores, block probe, temperature
calibration), cost_model/order_probe.json (DiffuMamba dependence probe), judge (verdict summaries) and traces (step traces).
Run from the repository root:  python scripts/figures/make_figs.py  ->  figs/*.pdf"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent.parent.parent
DATA = ROOT / "data" / "results" / "llada"
PROBE = ROOT / "data" / "cost_model" / "order_probe.json"
TRACE = ROOT / "data" / "traces"
JUDGE = ROOT / "data" / "judge"
OUT = ROOT / "figs"
OUT.mkdir(exist_ok=True)

# Okabe-Ito colours (colour-blind safe); grey is reserved for controls and references.
OURS, OURS_DARK, ORANGE, VERM, GREEN, PURPLE, SKY, GREY = (
    "#0072B2", "#003D66", "#E69F00", "#D55E00", "#009E73", "#CC79A7", "#56B4E9", "#8C8C8C")
INK, GRID = "#1a1a1a", "#e3e3e3"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.edgecolor": "#555555", "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    "pdf.fonttype": 42, "axes.titleweight": "normal"})
FULL = 6.5   # text width of the paper in inches


def score(name):
    return json.load(open(DATA / "cont_dev" / f"{name}.score.json"))


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


# ------------------------------------------------------------------------------------------------ method schematic
def fig_method():
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 1.75), gridspec_kw={"width_ratios": [1.15, 1]})
    # (a) one DAD pass on a toy strip of 32 positions
    ax = axes[0]
    n = 32
    committed = {1, 2, 6, 7, 8, 14, 20, 21, 27}
    H = [0.4 + 2.6 * abs(math.sin(0.7 * i + 1.3)) for i in range(n)]
    chosen = [(10, "1"), (24, "2"), (17, "3"), (3, "4")]     # greedy order: random start, then least added cost
    deferred = 30
    for i in range(n):
        if i in committed:
            ax.add_patch(Rectangle((i, 0), 0.92, 0.9, fc="#d9d9d9", ec="#7a7a7a", lw=0.5))
        else:
            ax.add_patch(Rectangle((i, 0), 0.92, 0.9, fc="white", ec="#7a7a7a", lw=0.5))
            ax.add_patch(Rectangle((i + 0.18, -0.08 - 0.22 * H[i]), 0.56, 0.22 * H[i], fc=SKY, ec="none"))
    for i, lab in chosen:
        ax.add_patch(Rectangle((i, 0), 0.92, 0.9, fc=OURS, ec=OURS_DARK, lw=0.6))
        ax.text(i + 0.46, 0.45, lab, ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")
        w = 1.2 + 1.1 * H[i]                                   # cost halo widens with entropy
        xs = [i + 0.46 + d / 10 for d in range(int(-w * 10 * 2), int(w * 10 * 2) + 1)]
        ys = [0.98 + 0.75 * math.exp(-((x - i - 0.46) / w) ** 2) for x in xs]
        ax.fill_between(xs, 0.98, ys, color=OURS, alpha=0.18, lw=0)
    ax.add_patch(Rectangle((deferred, 0), 0.92, 0.9, fc="white", ec=VERM, lw=1.0, hatch="////"))
    ax.annotate("repeats a 4-gram:\ndeferred", xy=(deferred + 0.46, 0.92), xytext=(deferred - 1.2, 2.05),
                fontsize=7.5, ha="center", color=VERM, arrowprops=dict(arrowstyle="-", color=VERM, lw=0.7))
    ax.text(0, 2.05, "cost halo of a chosen position\n(wider when its entropy is high)", fontsize=7.5, color=OURS, va="center")
    ax.text(-0.3, -0.62, "entropy $H_j$", fontsize=7.5, color="#2b7bb9", ha="right", va="center")
    ax.set_xlim(-3.2, n + 0.2); ax.set_ylim(-0.9, 2.5); ax.axis("off")
    ax.set_title("(a) Stage 1: one DAD pass", fontsize=9, loc="left")
    # (b) spaced revision: k = 4 shown (k = 12 in DADR-96)
    ax = axes[1]
    k, m = 4, 24
    for r in range(k):
        for i in range(m):
            masked = i % k == r
            ax.add_patch(Rectangle((i, -r * 1.25), 0.92, 0.9, fc=OURS if masked else "#d9d9d9",
                                   ec=OURS_DARK if masked else "#7a7a7a", lw=0.5))
        ax.text(-0.6, -r * 1.25 + 0.45, f"pass {r + 1}", ha="right", va="center", fontsize=7.5)
    ax.set_xlim(-4.2, m + 0.4); ax.set_ylim(-k * 1.25 + 0.1, 1.6); ax.axis("off")
    ax.set_title("(b) Stage 2: one sweep of spaced revision ($k=4$ shown)", fontsize=9, loc="left")
    fig.tight_layout(w_pad=0.8)
    fig.savefig(OUT / "method.pdf"); plt.close(fig)


# ------------------------------------------------------------------------------------------------ real traces
def fig_trace():
    arms = [("conf8", "Top-8 confidence (96 passes)", VERM), ("dusf8", "DUS post-filter (96 passes)", ORANGE),
            ("rcA", "DADR-96: DAD-48 draft, then revision", OURS)]
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 1.9), sharey=True)
    for ax, (arm, lab, col) in zip(axes, arms):
        r = json.load(open(TRACE / f"{arm}.json"))["rows"][0]
        pos = [i for i, t in enumerate(r["tok"]) if t[1] >= 0]
        step = [r["tok"][i][1] + 1 for i in pos]
        ax.scatter(pos, step, s=1.4, color=col, lw=0, rasterized=True)
        ax.set_xlim(0, 768); ax.set_ylim(97, 0); ax.set_yticks([1, 24, 48, 72, 96])
        ax.set_title(lab, fontsize=8.5); ax.grid(color=GRID, lw=0.4)
        ax.set_xlabel("position in the continuation")
        if arm == "rcA":
            ax.axhspan(48.5, 97, color=OURS, alpha=0.08, lw=0)
            ax.text(384, 73, "spaced revision\n(passes 49–96)", ha="center", va="center", fontsize=8, color=OURS_DARK)
    axes[0].set_ylabel("pass that wrote the position")
    fig.tight_layout(w_pad=1.0)
    fig.savefig(OUT / "trace.pdf", dpi=300); plt.close(fig)


def fig_trace_counts():
    r = json.load(open(TRACE / "rcA.json"))["rows"][0]
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 1.8), gridspec_kw={"width_ratios": [2.2, 1]})
    n = [len(p[2]) for p in r["passes"]]
    axes[0].bar(range(1, len(n) + 1), n, color=OURS, width=0.8)
    axes[0].set_xlabel("draft pass"); axes[0].set_ylabel("positions written")
    axes[0].grid(axis="y", color=GRID, lw=0.4)
    ch = [sum(1 for c in s[3] if c[1] != c[2] and c[4]) for s in r["sweeps"]]
    rej = [sum(1 for c in s[3] if not c[4]) for s in r["sweeps"]]
    sw = [sum(ch[k * 12:(k + 1) * 12]) for k in range(4)]
    rj = [sum(rej[k * 12:(k + 1) * 12]) for k in range(4)]
    axes[1].bar([1, 2, 3, 4], sw, color=OURS, label="token changed")
    axes[1].bar([1, 2, 3, 4], rj, bottom=sw, color=VERM, label="redraw rejected")
    axes[1].set_xticks([1, 2, 3, 4]); axes[1].set_xlabel("revision sweep")
    axes[1].set_ylabel("tokens (of 768)"); axes[1].set_ylim(0, max(sw) * 1.5)
    axes[1].legend(frameon=False, loc="upper right", fontsize=7.5)
    for ax in axes:
        ax.set_axisbelow(True)
    axes[1].grid(axis="y", color=GRID, lw=0.4)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT / "trace_counts.pdf"); plt.close(fig)
    return n, sw, rj


# ------------------------------------------------------------------------------------------------ dependence probe
def fig_dependence():
    d = json.load(open(PROBE))
    bins = d["pair_model_features"]["distance_bins"]
    coef = d["pair_model"]["distance+entropies"]
    rows = d["pairs_by_dist"]
    keys = [f"{lo}-{hi}" for lo, hi in bins]
    xs = list(range(len(bins)))
    labels = ["1", "2", "3–4", "5–8", "9–16", "17–32", "33–64", "65+"]
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.0))
    ax = axes[0]
    ax.plot(xs, [rows[k]["D_mean"] for k in keys], "o-", color=OURS, lw=1.3, ms=3.5, label="mean")
    ax.plot(xs, [rows[k]["D_median"] for k in keys], "s--", color=GREY, lw=1.1, ms=3, label="median")
    ax.set_ylabel(r"measured $D(i\to j)$ (nats)")
    ax.set_title("(a) Measured dependence")
    ax.legend(frameon=False)
    ax = axes[1]
    c0, w, a, b = coef[0], coef[1:1 + len(bins)], coef[-2], coef[-1]
    for H, col, mk, ls in ((0.5, SKY, "^", ":"), (2.0, OURS, "o", "-"), (5.0, OURS_DARK, "s", "--")):
        pred = [2 * math.exp(c0 + wk + (a + b) * math.log(H + 1e-4)) for wk in w]
        ax.plot(xs, pred, marker=mk, ls=ls, color=col, lw=1.3, ms=3.2, label=fr"$H_i=H_j={H:g}$")
    ax.set_ylabel(r"fitted cost $C(i,j)$ (nats)")
    ax.set_title("(b) Fitted cost model")
    ax.legend(frameon=False)
    for ax in axes:
        ax.set_yscale("log"); ax.set_xticks(xs); ax.set_xticklabels(labels)
        ax.set_xlabel(r"distance $|i-j|$"); ax.grid(color=GRID, lw=0.4)
    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT / "dependence.pdf"); plt.close(fig)


# ------------------------------------------------------------------------------------------------ main result
OPP = [("C96e-T0.9", "DAD-96 (no revision)"), ("bud0.062-T0.9", "Dependence budget"), None,
       ("remdmLh-T0.9", "CaRE-entropy"), ("remdmLc-T0.9", "ReMDM-confidence"), ("klass8-T0.9", "KLASS (random floor)"),
       ("dusf8", "DUS post-filter"), ("rand8", "Random 8"), ("bisect8-T0.9", "Bisection order"), ("remdmL-T0.9", "ReMDM-loop")]
REFS = [("qwen7b", "Qwen2.5-7B (AR)"), ("gold", "Human")]
ROUNDS = ("r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11/s0", "r11/s1", "r11/s2")


def judge_counts():
    """DADR (rcAe-T0.9, any seed) against each opponent at T 0.9: per-seed (wins, n)."""
    out = {}
    for r in ROUNDS:
        for k, v in json.load(open(JUDGE / r / "summary.json"))["pairs"].items():
            a, b = k.split(":")
            if not a.startswith("rcAe-T0.9"):
                continue
            sa = re.search(r"-s(\d)$", a)
            out.setdefault(re.sub(r"-s\d$", "", b), {})[sa.group(1) if sa else "0"] = (round(v["a_win_rate"] * v["n"]), v["n"])
    return out


def fig_results():
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.55), gridspec_kw={"width_ratios": [0.85, 1.25]})
    # (a) loop rates
    ax = axes[0]
    arms = [("conf8", "Top-8 confidence (96)"), ("thr0.7", r"Fast-dLLM $\tau{=}0.7$ (140)"), ("thr0.9", r"Fast-dLLM $\tau{=}0.9$ (194)"),
            ("eb1", r"EB-Sampler $\gamma{=}1$ (656)"), ("eb4", r"EB-Sampler $\gamma{=}4$ (568)"), ("rand8", "Random 8 (96)"),
            ("dusf8", "DUS post-filter (96)"), ("rcAe-T0.9", "DADR-96 (96)")]
    deg = [score(a)["degenerate_rows"] / score(a)["n"] * 100 for a, _ in arms]
    cols = [VERM] * 5 + [GREY, ORANGE, OURS]
    ax.barh(range(len(arms)), deg, color=cols, height=0.68)
    for i, v in enumerate(deg):
        ax.text(v + 2, i, f"{v:.1f}%", va="center", fontsize=7.5)
    ax.set_yticks(range(len(arms))); ax.set_yticklabels([l for _, l in arms]); ax.invert_yaxis()
    ax.set_xlabel("outputs in a repetition loop (%)"); ax.set_xlim(0, 118)
    ax.set_title("(a) Repetition loops (passes in parentheses)", loc="left")
    # (b) judge forest plot
    ax = axes[1]
    jc = judge_counts()
    rows = OPP + [None] + REFS
    y = 0
    yt, yl = [], []
    for row in rows:
        if row is None:
            y += 0.6
            continue
        key, lab = row
        seeds = jc[key]
        k = sum(w for w, _ in seeds.values()); n = sum(m for _, m in seeds.values())
        p, lo, hi = wilson(k, n)
        ref = key in ("qwen7b", "gold")
        col = GREY if ref else OURS
        ax.plot([lo * 100, hi * 100], [y, y], color=col, lw=2.0, solid_capstyle="butt")
        ax.plot(p * 100, y, "o", color=col, ms=4.5, zorder=3)
        for w, m in seeds.values():
            ax.plot(w / m * 100, y + 0.3, "|", color=INK, ms=6, mew=0.9)
        ax.text(101.5, y, f"{p * 100:.0f}%  ({k}/{n})", va="center", fontsize=7.5)
        yt.append(y); yl.append(lab); y += 1
    ax.axvline(50, color="#555555", ls="--", lw=0.8)
    ax.set_yticks(yt); ax.set_yticklabels(yl); ax.invert_yaxis()
    ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("pairs in which the judge preferred DADR-96 (%)")
    ax.set_title("(b) Blind judge: DADR-96 vs. each decoder", loc="left")
    fig.tight_layout(w_pad=1.0)
    fig.savefig(OUT / "results.pdf"); plt.close(fig)
    return {k: v for k, v in jc.items()}


# ------------------------------------------------------------------------------------------------ spaced masking probe
def fig_probe():
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 1.9), sharey=True)
    for ax, (f, title) in zip(axes, (("block_probe_draft.json", "(a) DUS drafts"), ("block_probe_gold.json", "(b) Human continuations"))):
        d = json.load(open(DATA / "block_probe" / f))["by_spacing"]
        for kind, c, m, ls, lab in (("spaced", OURS, "o", "-", "every $k$-th masked"),
                                    ("random", GREY, "s", "--", "same count, random")):
            pts = sorted((e["k"], e["kl_mean"]) for e in d if e["kind"] == kind)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=m, ls=ls, color=c, lw=1.2, ms=3, label=lab)
        ax.axvline(12, color="#555555", ls=":", lw=0.9)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks([2, 4, 8, 12, 24, 48])
        ax.set_xticklabels([2, 4, 8, 12, 24, 48]); ax.minorticks_off()
        ax.set_xlabel("spacing $k$"); ax.set_title(title); ax.grid(color=GRID, lw=0.4)
    axes[0].set_ylabel("KL (nats)")
    axes[0].legend(frameon=False, loc="lower left", fontsize=7.5)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT / "probe.pdf"); plt.close(fig)


# ------------------------------------------------------------------------------------------------ entropy matching
def fig_calibration():
    c = json.load(open(DATA / "calibration.json"))
    show = [("rand8e", "Random 8", GREY, "s", "--"), ("dusf8e", "DUS post-filter", ORANGE, "^", "-."),
            ("remdmL", "ReMDM-loop", PURPLE, "D", ":"), ("C96e", "DAD-96", SKY, "v", "--"), ("rcAe", "DADR-96", OURS, "o", "-")]
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.1))
    for a, lab, col, mk, ls in show:
        pts = c["arms"][a]["points"]
        for ax, key in zip(axes, ("entropy", "gen_ppl")):
            ax.plot([p["tau"] for p in pts], [p[key] for p in pts], marker=mk, ls=ls, ms=3.2, color=col, label=lab, lw=1.2)
    axes[0].axhline(c["target_entropy"], color=INK, ls="-", lw=0.6)
    axes[0].text(0.9, c["target_entropy"] + 0.04, "human text", fontsize=7.5)
    axes[1].axhline(22.7, color=INK, ls="-", lw=0.6); axes[1].text(1.4, 19, "human text", fontsize=7.5, ha="right", va="top")
    axes[1].set_yscale("log")
    axes[1].set_yticks([10, 20, 50, 100, 200, 500, 1000]); axes[1].set_yticklabels(["10", "20", "50", "100", "200", "500", "1000"])
    axes[1].minorticks_off()
    for ax in axes:
        ax.set_xlabel("sampling temperature"); ax.grid(color=GRID, lw=0.4)
    axes[0].set_ylabel("unigram entropy (nats)"); axes[1].set_ylabel("Gen PPL")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(w_pad=3.0, rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "calibration.pdf"); plt.close(fig)


if __name__ == "__main__":
    fig_method()
    fig_trace()
    print("trace counts", fig_trace_counts())
    fig_dependence()
    print("judge", fig_results())
    fig_probe()
    fig_calibration()
    old = OUT / "collapse.pdf"
    if old.exists():
        old.unlink()
    print(sorted(p.name for p in OUT.glob("*.pdf")))
