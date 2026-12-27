#!/usr/bin/env python3
"""Draw the two nomos benchmark plates from the benchmark results stored beside this script.

Every plotted value, and every count, mean or win/loss total written on the plates, is
computed from those files. Headline totals are recomputed from the per-dataset rows and
checked against the stored summary before anything is drawn, and a title that states a
finding is checked against the numbers it rests on.

    python3 figures/make_figures.py

reads figures_v280_provenance.json from the folder this script is in and writes there.
The v2.2.0 scores, the number of links behind each direction score, the full incumbent
table and the v2.6.0 stress tests come from figures_v260_provenance.json, the results file
of the v2.6.0 release; the number of links planted in the CLR test comes from
figures_v250_provenance.json. --provenance, --previous, --older and --out-dir change these paths.

Writes fig1_nomos_benchmark_plate and fig2_nomos_scaling_calibration as 300-dpi PNG and
vector PDF. Needs matplotlib and numpy. Text is set in DejaVu Sans, which matplotlib
ships, so the same matplotlib version draws the same files on any machine.
"""
from __future__ import annotations

import argparse
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

NEW, MID, OLD, INC = "#22337F", "#5B8DD6", "#8E949E", "#E0921A"
MID_TXT, OLD_TXT, INC_TXT, BAD = "#2F62AD", "#5F646D", "#8F5B08", "#B83227"
INK, MUTED, RULE, BAND, CLEAR = "#1E1E1E", "#565B64", "#C9CDD4", "#F4F5F8", "#E9ECF6"
FS, FS_SMALL, FS_TITLE = 8.4, 7.8, 9.8
TIE = 0.02  # an accuracy within 2% of the best incumbent counts as a tie

NAME = {"new": "v2.8.0", "mid": "v2.6.0", "old": "v2.2.0"}
TONE = {"new": NEW, "mid": MID_TXT, "old": OLD_TXT}

GROUPS = [
    ("DREAM4, simulated", ["dream4_net1", "dream4_net2", "dream4_net3", "dream4_net4", "dream4_net5"]),
    ("DREAM5, simulated and microarray",
     ["dream5_net1_insilico", "dream5_net3_ecoli", "dream5_net4_scerevisiae"]),
    ("Single-cell and Perturb-seq",
     ["frangieh2021_melanoma_cite", "papalexi2021_thp1_eccite", "replogle2022_k562_essential",
      "neurips2021_bmmc_multidonor", "jackson2020_yeast_sc"]),
]
SIMULATED = GROUPS[0][1] + ["dream5_net1_insilico"]
ECOLI, SCER = r"$\it{E.\/coli}$", r"$\it{S.\/cerevisiae}$"
ROW = {
    "dream4_net1": "Network 1", "dream4_net2": "Network 2", "dream4_net3": "Network 3",
    "dream4_net4": "Network 4", "dream4_net5": "Network 5",
    "dream5_net1_insilico": "Network 1, simulated", "dream5_net3_ecoli": ECOLI, "dream5_net4_scerevisiae": SCER,
    "frangieh2021_melanoma_cite": "Frangieh, melanoma", "papalexi2021_thp1_eccite": "Papalexi, THP-1",
    "replogle2022_k562_essential": "Replogle, K562", "neurips2021_bmmc_multidonor": "NeurIPS, bone marrow",
    "jackson2020_yeast_sc": "Jackson, yeast",
}
METHOD = {"CellOracleRidge": "CellOracle ridge"}  # other methods are shown under their own names
BMMC = "neurips2021_bmmc_multidonor"
FOLD = [("auprc_ratio", "mean_auprc_ratio", ("AUPRC",)), ("epr", "mean_epr", ("overall",)),
        ("wT_epr", "mean_wT_epr", ("per", "target")), ("wR_epr", "mean_wR_epr", ("per", "regulator"))]
FRAC = [("dir_acc", "mean_dir_acc", ("Edge", "direction")), ("auroc", "mean_auroc", ("overall",)),
        ("wT_auroc", "mean_wT_auroc", ("per", "target")), ("wR_auroc", "mean_wR_auroc", ("per", "regulator"))]


# ---------------------------------------------------------------- data

class Results:
    def __init__(self, path, previous, older):
        d, p, o = (json.loads(Path(f).read_text()) for f in (path, previous, older))
        self.d, self.prev = d, p
        self.run = {"new": d["v2_8_0_same_harness"], "mid": d["v2_6_0_same_harness"], "old": p["v2_2_0_same_harness"]}
        self.before = p["v2_5_0_same_harness"]["per_dataset"]
        self.inc, self.best = p["open_incumbents_batch1"], d["best_incumbent_per_dataset"]
        self.pairs = p["dir_n_pairs_all13"]
        self.planted = o["paired_signed_arm_depth_34cfg_l4"]["v2_5_0"]["planted_clr_r0.5"]["total_true"]
        self.ids = [k for _, ks in GROUPS for k in ks]
        self.real = [k for k in self.ids if k not in SIMULATED]
        for r in self.run.values():
            assert set(r["per_dataset"]) == set(self.ids) == set(self.best) == set(self.pairs)
        for k in ("v2_6_0_same_harness", "best_incumbent_per_dataset"):
            assert d[k] == p[k], k  # the two files describe the same earlier runs
        self._check()

    def v(self, run, key, metric):
        value = self.run[run]["per_dataset"][key][metric]
        if metric != "dir_acc":
            return value
        halves = 2 * self.pairs[key]  # a tied link counts as half right
        exact = round(value * halves) / halves
        assert abs(exact - value) < 1e-4, (run, key)  # stored to four decimals
        return exact if halves < 1e4 else value  # with more links than that, four decimals do not fix the count

    def short(self, key):
        """Dataset name that reads alone, without its group."""
        return f"DREAM{key[5]} net {ROW[key].split(',')[0][-1]}" if key in SIMULATED else ROW[key]

    def mean(self, run, metric, keys=None):
        return float(np.mean([self.v(run, k, metric) for k in keys or self.ids]))

    def change(self, metric, keys=None):
        return np.array([self.v("new", k, metric) - self.v("mid", k, metric) for k in keys or self.ids])

    def outcome(self, key, metric, run="new"):
        """Win, tie or loss against the best incumbent; a tie is a difference within 2% (or 0.01)."""
        a, b = self.v(run, key, metric), self.best[key][BEST[metric]]
        tol = max(0.01, TIE * max(abs(a), abs(b)))
        return "win" if a - b > tol else "loss" if b - a > tol else "tie"

    def tally(self, metric, run="new"):
        o = [self.outcome(k, metric, run) for k in self.ids]
        return o.count("win"), o.count("tie"), o.count("loss")

    def _check(self):
        for r, data in self.run.items():
            for metric, field, _ in FOLD + FRAC:
                assert abs(self.mean(r, metric) - data["summary"][field]) < 2e-4, (r, field)
            for metric, field in (("epr", "wtl_epr_vs_best_inc"), ("auprc_ratio", "wtl_apr_vs_best_inc")):
                assert "/".join(map(str, self.tally(metric, r))) == data["summary"][field], (r, field)
        for k in self.ids:
            assert set(self.inc[k]["methods"]) == set(self.d["evaluated_incumbents"])
            ok = {m: r for m, r in self.inc[k]["methods"].items() if r["status"] == "ok"}
            assert ok and {r["status"] for r in self.inc[k]["methods"].values()} <= {"ok", "timeout"}
            for metric, best in BEST.items():
                top = max(ok, key=lambda m: ok[m][metric])
                assert abs(ok[top][metric] - self.best[k][best]) < 1e-9, (k, metric)
                assert abs(ok[self.best[k][best + "_method"]][metric] - ok[top][metric]) < 1e-9, (k, metric)
        runs = [r for g in self.d["matched_gpu_same_l4_and_l40s_scaling"].values() for r in g.values()]
        for r in [v for run in runs for v in run.values()] + [v for v in self.d["matched_gpu_same_l4_open13"].values() if isinstance(v, dict)]:
            assert abs(r["host_mib"] + r["vram_mib"] - r["combined_mib"]) < 0.11


BEST = {"epr": "best_epr", "auprc_ratio": "best_apr"}


def boot_mean_ci(x, n=20000, seed=0):
    """95% bootstrap interval of a mean, resampling datasets."""
    x = np.asarray(x, float)
    m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


def wilson(k, n, z=1.96):
    p, c = k / n, z * z / n
    mid, half = (p + c / 2) / (1 + c), z * np.sqrt(p * (1 - p) / n + c / (4 * n)) / (1 + c)
    return mid - half, mid + half


def fixed(v, digits):
    """A stored value rounded half up, as in the README tables."""
    return str(Decimal(str(v)).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP))


def some(n, one, many):
    return f"{n} {one if n == 1 else many}"


def signed(x, digits=None):
    digits = (1 if abs(x) >= 1 else 2) if digits is None else digits
    s = f"{x:+.{digits}f}"
    return (s if float(s) else "0").replace("-", "\u2212")


# ---------------------------------------------------------------- drawing helpers

def set_style():
    fam = "DejaVu Sans"
    mpl.rcParams.update({
        "font.family": fam, "mathtext.fontset": "custom", "mathtext.rm": fam, "mathtext.it": f"{fam}:italic", "mathtext.cal": fam,
        "font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS_SMALL, "ytick.labelsize": FS_SMALL,
        "axes.linewidth": 0.8, "axes.edgecolor": "#3A3A3A", "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": "#3A3A3A", "ytick.color": "#3A3A3A", "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "axes.spines.top": False, "axes.spines.right": False, "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.major.width": 0.8, "ytick.major.width": 0.8, "axes.grid": False, "legend.frameon": False,
        "savefig.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True})


class Page:
    """Axes and text placed in inches from the top-left corner."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w, h))

    def axes(self, x, y, w, h, **kw):
        return self.fig.add_axes([x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h], facecolor="none", **kw)

    def canvas(self, x, y, w, h):
        """Axes measured in inches, y downwards, for tables."""
        ax = self.axes(x, y, w, h)
        ax.set(xlim=(0, w), ylim=(h, 0)); ax.axis("off")
        return ax

    def text(self, x, y, s, **kw):
        kw.setdefault("va", "baseline")
        return self.fig.text(x / self.w, 1 - y / self.h, s, **kw)

    def title(self, x, y, letter, s, *notes):
        self.text(x, y, letter, fontsize=13, fontweight="bold")
        self.text(x + 0.22, y, s, fontsize=FS_TITLE)
        for i, note in enumerate(notes):
            self.text(x + 0.22, y + 0.19 + 0.155 * i, note, fontsize=FS_SMALL, color=MUTED)

    def key(self, x, y, items, gap=0.26):
        """Marker and name pairs on one line."""
        r = self.fig.canvas.get_renderer()
        for draw, label, color in items:
            ax = self.axes(x, y - 0.115, 0.15, 0.15)
            ax.set(xlim=(-1, 1), ylim=(-1, 1)); ax.axis("off")
            draw(ax, 0, 0)
            t = self.text(x + 0.2, y, label, color=color, fontsize=FS)
            x = t.get_window_extent(r).x1 / self.fig.dpi + gap


def m_new(ax, x, y, s=24, **kw):
    ax.scatter(x, y, s=s, color=NEW, edgecolor="white", linewidth=0.4, zorder=6, clip_on=False, **kw)


def m_mid(ax, x, y, s=54, **kw):
    ax.scatter(x, y, s=s, facecolor="none", edgecolor=MID, linewidth=1.5, zorder=5.6, clip_on=False, **kw)


def m_old(ax, x, y, s=92, **kw):
    """An open square around the ring, so that three equal values are all visible."""
    ax.scatter(x, y, s=s, marker="s", facecolor="none", edgecolor=OLD, linewidth=1.1, zorder=5.4, clip_on=False, **kw)


def m_inc(ax, x, y, s=190, **kw):
    """A tick taller than the other marks: the bar to beat, visible where a version ties with it."""
    ax.scatter(x, y, s=s, marker="|", color=INC, linewidth=2.4, zorder=5.8, clip_on=False, **kw)


MARK = {"new": m_new, "mid": m_mid, "old": m_old}


def log_ticks(axis, ticks, fmt=lambda v: f"{v:g}"):
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(lambda v, _: fmt(v)))
    axis.set_minor_locator(NullLocator()); axis.set_minor_formatter(NullFormatter())


def bare_y(ax):
    ax.spines["left"].set_visible(False)
    ax.set_yticks([])


# ---------------------------------------------------------------- figure 1

def fig1_datasets(pg, R, x, y, unit=0.215):
    """A: every dataset against the best incumbent on that dataset, by two measures."""
    slots, bands, pos = [], [], 0.0
    for name, keys in GROUPS:
        bands.append((name, pos, pos + 1 + len(keys)))
        slots += [(k, pos + 1.45 + i) for i, k in enumerate(keys)]
        pos += 1 + len(keys) + 0.35
    total = pos - 0.35
    W, H, lab = pg.w - 2 * x, total * unit, 1.5
    back = pg.canvas(x, y, W, H); back.set_ylim(total, 0); back.set_zorder(-1)
    for name, a, b in bands:
        back.add_patch(Rectangle((0, a), W, b - a, fc=BAND, ec="none"))
        back.text(0.07, a + 0.55, name, fontsize=FS_SMALL, fontweight="bold", color=MUTED, va="center")
    for k, yy in slots:
        back.text(lab, yy, ROW[k], ha="right", va="center", fontsize=FS)
    tone = {"win": NEW, "tie": MUTED, "loss": BAD}
    blocks = [("epr", lab + 0.14, 1.98, (1.7, 50), [2, 5, 10, 20, 40], "Early precision ratio"),
              ("auprc_ratio", lab + 3.96, 1.66, (1.0, 33), [1, 2, 5, 10, 20], "AUPRC ratio")]
    for metric, x0, w, lim, ticks, label in blocks:
        ax = pg.axes(x + x0, y, w, H)
        ax.set_xscale("log"); ax.set_xlim(*lim); ax.set_ylim(total, 0); bare_y(ax)
        name_x, gain_x = x0 + w + 0.12, x0 + w + 1.55
        for k, yy in slots:
            best, new, out = R.best[k][BEST[metric]], R.v("new", k, metric), R.outcome(k, metric)
            ax.plot([best, new], [yy, yy], color=tone[out], lw=2.4, alpha=0.32, solid_capstyle="butt", zorder=2)
            m_inc(ax, best, yy)
            for run in ("old", "mid", "new"):
                MARK[run](ax, R.v(run, k, metric), yy)
            m = R.best[k][BEST[metric] + "_method"]
            back.text(name_x, yy, METHOD.get(m, m), color=INC_TXT, va="center", fontsize=FS_SMALL)
            back.text(gain_x, yy, signed(new - best), color=tone[out], ha="right", va="center", fontsize=FS_SMALL,
                      fontweight="normal" if out == "tie" else "bold")
        head = bands[0][1] + 0.55
        back.text(name_x, head, "Best incumbent", fontsize=FS_SMALL, color=MUTED, va="center")
        back.text(gain_x, head, "Gain", fontsize=FS_SMALL, color=MUTED, ha="right", va="center")
        log_ticks(ax.xaxis, ticks); ax.set_xlabel(f"{label}, fold over random (log scale)", labelpad=3)
    n = len(R.ids)
    (w, t, l), (aw, at, al) = R.tally("epr"), R.tally("auprc_ratio")
    assert l == 0 and w + t == n and R.tally("epr", "mid") == (w, t, l) and R.tally("auprc_ratio", "mid") == (aw, at, al)
    assert R.tally("epr", "old") == (n, 0, 0)
    gain = [R.v("new", k, "epr") - R.best[k]["best_epr"] for k in R.ids]
    lo, hi = boot_mean_ci(gain)
    pg.title(x, y - 0.5, "A", f"Early precision beats the best incumbent on {w} of {n} benchmarks and ties on the other {t}",
             f"Mean early precision ratio {R.mean('new', 'epr'):.2f} against {np.mean([R.best[k]['best_epr'] for k in R.ids]):.2f} "
             f"for the best incumbent on each dataset: mean gain {signed(np.mean(gain), 2)} (95% CI {lo:.1f} to {hi:.1f}). Tie: within {100 * TIE:.0f}%.",
             f"On AUPRC (mean ratio {R.mean('new', 'auprc_ratio'):.2f}), {some(aw, 'win', 'wins')}, {some(at, 'tie', 'ties')} and {some(al, 'loss', 'losses')}. "
             f"The counts are the same as in v2.6.0; v2.2.0 won all {n} on early precision.")
    return y + H


def fig1_direction(pg, R, x, y, w, unit=0.205):
    """B: share of regulator-to-regulator links pointed the right way, on the real datasets."""
    lab, num = 1.38, 1.08  # inches left of the axis for names, right of it for the score and its interval
    pw = w - lab - num
    order = sorted(R.real, key=lambda k: -R.v("new", k, "dir_acc"))
    rows = [(ROW[k].split(",")[0].replace("NeurIPS", "Bone marrow"), [k]) for k in order]
    rows += [(f"Mean, {len(R.real)} real", R.real), (f"{len(SIMULATED)} simulated", SIMULATED), (f"all {len(R.ids)}", R.ids)]
    ys = [0.55 + i + 0.3 * (i >= len(order)) for i in range(len(rows))]
    H = (ys[-1] + 0.6) * unit
    ax = pg.axes(x + lab, y, pw, H)
    ax.set_xlim(0.34, 1.03); ax.set_ylim(ys[-1] + 0.6, 0); bare_y(ax)
    ax.axvspan(0.34, 0.5, color="#F7E3DF", lw=0, zorder=0)
    ax.axvline(0.5, color=BAD, lw=0.9, zorder=1)
    tr, clear = ax.get_yaxis_transform(), 0
    side = dict(transform=tr, va="center", fontsize=FS_SMALL)
    for yy, (name, keys) in zip(ys, rows):
        score, n = R.mean("new", "dir_acc", keys), sum(R.pairs[k] for k in keys)
        for r in ("old", "mid", "new"):
            MARK[r](ax, R.mean(r, "dir_acc", keys), yy)
        ax.text(-0.55 / pw, yy, name, transform=tr, ha="right", va="center", fontsize=FS)
        ax.text(-0.09 / pw, yy, f"{n:,}", ha="right", color=MUTED, **side)
        ax.text(1 + 0.47 / pw, yy, f"{score:.{3 if len(keys) == 1 else 4}f}", ha="right", color=NEW, fontweight="bold", **side)
        if len(keys) == 1:
            lo, hi = wilson(score * n, n)
            clear += lo > 0.5
            ax.plot([lo, hi], [yy, yy], color=NEW, lw=1.0, zorder=3.5, solid_capstyle="butt")
            ax.text(1 + num / pw, yy, f"{lo:.2f}\u2013{hi:.2f}", ha="right", color=MUTED, **side)
    for xx, text in ((-0.09, "Links"), (pw + 0.47, NAME["new"]), (pw + num, "95% CI")):
        ax.text(xx / pw, -0.2, text, ha="right", color=MUTED, **side)
    ax.plot([-lab / pw, 1 + num / pw], [len(order) + 0.2] * 2, color=RULE, lw=0.8, transform=tr, clip_on=False)
    ax.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Share of links pointed the right way", labelpad=3)
    below = {r: sum(R.v(r, k, "dir_acc") < 0.5 for k in R.real) for r in NAME}
    assert below["new"] == below["mid"] == 0 < below["old"] and not R.change("dir_acc").any()
    pg.title(x, y - 0.74, "B", f"Direction stays above chance on all {len(R.real)} real sets",
             f"The 95% CI (thin line) clears chance on {clear} of {len(R.real)}.",
             f"v2.2.0 was below chance (red zone) on {below['old']}.",
             f"All {len(R.ids)} scores are the same as in v2.6.0.")
    return y + H


def ink_on(fill):
    """Black or white text, whichever has more contrast with the fill."""
    def light(color):
        rgb = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(color)]
        return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2] + 0.05
    return "white" if 1.05 / light(fill) > light(fill) / light(INK) else INK


GiB = 1024  # MiB


def times(a, b):
    """How many times larger the first value is, to two decimals."""
    return f"{a / b:.2f}\u00d7"


def fig1_headline(pg, R, x, y, w, unit=0.2):
    """C: peak memory and fit time of both versions on the same hardware, for a small, a large and the full set of data."""
    l4, cpu = R.d["matched_gpu_same_l4_and_l40s_scaling"]["l4"], R.d["matched_cpu_16vcpu_c3d"]["cohorts"]
    full = R.d["matched_gpu_same_l4_open13"]
    full = {"v2_6_0": full["v2_6_0_torch_gpu"], "v2_8_0": full["v2_8_0_native_fp64_gpu"]}
    small, big = l4["cold_dream4"], cpu["synth_150k_2k"]
    assert full["v2_6_0"]["torch_loaded"] and not full["v2_8_0"]["torch_loaded"]
    rows = [("DREAM4 network 1, L4 GPU", small, "combined_mib", "fit_s"),
            (f"{big['n']:,} cells \u00d7 {big['g']:,} genes, CPU with 16 virtual cores", big, "vmhwm_mib", "fit_s"),
            (f"All {len(R.ids)} benchmarks, L4 GPU", full, "combined_mib", "total_fit_s")]
    lab, gap, text_w = 0.98, 0.22, 0.72
    pw, step = (w - lab - gap) / 2, 0.36 + 2 * unit + 0.17
    for i, (name, run, mem, sec) in enumerate(rows):
        y0 = y + i * step
        pg.text(x, y0 + 0.02, name, fontsize=FS_SMALL, fontweight="bold", color=MUTED)
        for j, (field, unit_name) in enumerate(((mem, "MiB"), (sec, "s"))):
            a, b = run["v2_6_0"][field], run["v2_8_0"][field]
            x0 = x + lab + j * (pw + gap)
            if j == 0:
                head = f"{times(a, b)} less memory" if a / b > 1.2 else f"{(a - b) / GiB:.2f} GiB less memory"
            else:
                head = f"{times(a, b)} faster" if a > b else f"{100 * (b / a - 1):.0f}% slower"
            pg.text(x0, y0 + 0.22, head, fontsize=FS, fontweight="bold", color=NEW if b < a else BAD)
            ax = pg.axes(x0, y0 + 0.28, pw - text_w, 2 * unit)
            ax.set_xlim(0, max(a, b)); ax.set_ylim(2, 0); ax.set_yticks([]); ax.set_xticks([]); ax.spines["bottom"].set_visible(False)
            for k, (r, v, color) in enumerate((("mid", a, MID), ("new", b, NEW))):
                bold = "bold" if r == "new" else "normal"
                ax.barh(k + 0.5, v, height=0.74, color=color, zorder=2)
                ax.annotate(f"{v:,.0f} {unit_name}" if unit_name == "MiB" else f"{fixed(v, 2 if v < 10 else 1)} {unit_name}", (v, k + 0.5), (4, 0),
                            textcoords="offset points", va="center_baseline", fontsize=FS_SMALL, color=TONE[r], fontweight=bold)
                if j == 0:
                    pg.text(x + lab - 0.09, y0 + 0.28 + (k + 0.5) * unit, f"nomos {NAME[r]}", ha="right", va="center_baseline", fontsize=FS_SMALL, color=TONE[r], fontweight=bold)
    pairs = [v for g in R.d["matched_gpu_same_l4_and_l40s_scaling"].values() for v in g.values()]
    assert all(v["v2_8_0"]["combined_mib"] < v["v2_6_0"]["combined_mib"] for v in pairs + [full])
    assert all(v["v2_8_0"][f] < v["v2_6_0"][f] for v in cpu.values() for f in ("vmhwm_mib", "fit_s", "total_s"))
    wide, slower = l4["wide_5k_36k"], full["v2_8_0"]["total_fit_s"] / full["v2_6_0"]["total_fit_s"] - 1
    worst = max(pairs, key=lambda v: v["v2_8_0"]["fit_s"] / v["v2_6_0"]["fit_s"])
    assert worst is wide and 0 < slower < 0.03
    pg.title(x, y - 0.89, "C", "Less memory in every run, faster on a CPU, level overall on a GPU",
             "Same hardware for both versions, one run each. Peak memory: host RAM and GPU",
             f"memory. Time: the fit alone; start to finish, the first two are {times(small['v2_6_0']['proc_s'], small['v2_8_0']['proc_s'])} and {times(big['v2_6_0']['total_s'], big['v2_8_0']['total_s'])} faster.",
             f"One GPU case is much slower: 5,000 cells \u00d7 36,601 genes, {wide['v2_6_0']['fit_s']:.0f} s to {wide['v2_8_0']['fit_s']:.0f} s.")
    return y + 3 * step - 0.17


GAIN_MAP = LinearSegmentedColormap.from_list("gain", ["#A62B20", "#E9A79F", "#FFFFFF", "#A9B9E6", "#22337F"])
FULL = (6, 1)  # changes drawn at full color: percent, and points
SAME = 1e-9  # two stored scores are the same number


def power(v):
    """A small number as 2.57 x 10^-11."""
    m, e = f"{v:.2e}".split("e")
    return f"{m} \u00d7 10$^{{\\minus {-int(e)}}}$"


def m_all(ax, x, y, s=24, **kw):
    ax.scatter(x, y, s=s, marker="D", facecolor="white", edgecolor=NEW, linewidth=1.1, zorder=5.5, clip_on=False, **kw)


def fig1_same(pg, R, x, y, w, unit=0.215):
    """D: v2.8.0 minus v2.6.0 on every dataset and measure, and v2.8.0 on a CPU minus v2.8.0 on a GPU."""
    lab, gap, cw, head, sep = 1.42, 0.14, 0.455, 0.8, 0.09
    cols = [(m, h, lab + i * cw, True) for i, (m, _, h) in enumerate(FOLD)]
    cols += [(m, h, lab + gap + (4 + i) * cw, False) for i, (m, _, h) in enumerate(FRAC)]
    grid = len(R.ids) * unit + 2 * sep
    H = head + grid + 0.36 + 3 * unit
    ax = pg.canvas(x, y, w, H)
    for x0, text, sub in ((lab, "Change from v2.6.0, %", "Early precision"), (lab + gap + 4 * cw, "Change, points (1 = 0.01)", "AUROC")):
        for a, b, yy, label, kw in ((0, 4, 0.09, text, dict(fontweight="bold", color=MUTED)), (1, 4, 0.36, sub, dict(color=INK))):
            ax.text(x0 + (a + b) / 2 * cw, yy, label, ha="center", va="baseline", fontsize=FS_SMALL, **kw)
            ax.plot([x0 + a * cw + 0.05, x0 + b * cw - 0.05], [yy + 0.07] * 2, color=RULE, lw=0.8)
    for m, lines, x0, _ in cols:
        for i, line in enumerate(lines):
            ax.text(x0 + cw / 2, head - 0.06 - 0.13 * (len(lines) - 1 - i), line, ha="center", va="baseline", fontsize=7.0, color=INK)

    # right-hand block: the same fit on a CPU and on a GPU
    parity = R.d["cpu_vs_native_cuda_fp64_parity_13_of_13"]
    by = parity["per_dataset"]
    assert set(by) == set(R.ids) and all(v["cpu_calls"] == v["gpu_calls"] and v["flips"] == 0 for v in by.values())
    assert max(v["max_dw"] for v in by.values()) == parity["worst_max_dw"] and max(v["rel_l2"] for v in by.values()) == parity["worst_rel_l2"]
    px, pw, lim = 5.48, 1.46, (6e-17, 1e-6)
    bx = pg.axes(x + px, y + head, pw, grid)
    bx.set_xscale("log"); bx.set_xlim(*lim); bx.set_ylim(grid, 0); bare_y(bx)
    for eps, name in ((np.finfo(np.float64).eps, "Double"), (np.finfo(np.float32).eps, "Single")):
        bx.axvline(eps, color=OLD, lw=0.9, ls=(0, (3, 2)), zorder=1)
        bx.text(eps, -0.06, name, ha="center", va="baseline", fontsize=7.2, color=OLD_TXT)
    bx.xaxis.set_major_locator(FixedLocator([1e-15, 1e-12, 1e-9, 1e-6])); bx.xaxis.set_minor_locator(NullLocator())
    bx.set_xticklabels([f"10$^{{\\minus {n}}}$" for n in (15, 12, 9, 6)])
    bx.set_xlabel("Difference (log scale)", labelpad=2)
    ax.text((px + w) / 2, 0.09, "v2.8.0 on a CPU against v2.8.0 on a GPU", ha="center", va="baseline", fontsize=FS_SMALL, fontweight="bold", color=MUTED)
    ax.plot([px, w], [0.16] * 2, color=RULE, lw=0.8)
    pg.key(x + px, y + 0.38, [(m_new, "Largest", INK), (m_all, "Overall", INK)], gap=0.16)
    c_val, c_call, c_flip = px + pw + 0.79, w - 0.45, w
    for cx, lines in ((c_val, ("Largest", "difference")), (c_call, ("Links", "called")), (c_flip, ("Calls", "differ"))):
        for i, line in enumerate(lines):
            ax.text(cx, head - 0.06 - 0.13 * (1 - i), line, ha="right", va="baseline", fontsize=7.2, color=INK)

    yy, change, tiny = head, {}, []
    for _, keys in GROUPS:
        for k in keys:
            mid = yy + unit / 2
            ax.text(lab - 0.07, mid, R.short(k), ha="right", va="center_baseline", fontsize=FS)
            for m, _, x0, rel in cols:
                a, b = R.v("mid", k, m), R.v("new", k, m)
                val = change[k, m] = 0.0 if abs(a - b) < SAME else 100 * (b / a - 1) if rel else 100 * (b - a)
                fill = GAIN_MAP(0.5 + np.clip(val / FULL[not rel], -1, 1) / 2)
                if abs(val) < 0.1:
                    fill = to_rgb("#FAFBFD")
                ax.add_patch(Rectangle((x0 + 0.01, yy + 0.01), cw - 0.02, unit - 0.02, fc=fill, ec="#DDE0E7", lw=0.5))
                if not val:
                    ax.text(x0 + cw / 2, mid, "=", ha="center", va="center_baseline", fontsize=7.2, color=MUTED, zorder=5)
                else:
                    small = abs(val) < 0.1
                    tiny += [(k, m)] if small else []
                    ax.text(x0 + cw / 2, mid, "<0.1" if small else signed(val, 1), ha="center", va="center_baseline", fontsize=7.2 if small else FS_SMALL,
                            color=MUTED if small else ink_on(fill[:3]), fontweight="normal" if small else "bold", zorder=5)
            r = by[k]
            bx.axhline(mid - head, color="#E3E5EA", lw=0.8, zorder=0.5)
            bx.plot([r["rel_l2"], r["max_dw"]], [mid - head] * 2, color=NEW, lw=2.0, alpha=0.25, solid_capstyle="butt", zorder=2)
            m_all(bx, r["rel_l2"], mid - head); m_new(bx, r["max_dw"], mid - head)
            ax.text(c_val, mid, power(r["max_dw"]), ha="right", va="center_baseline", fontsize=FS_SMALL, color=NEW)
            ax.text(c_call, mid, str(r["gpu_calls"]), ha="right", va="center_baseline", fontsize=FS_SMALL, color=INK)
            ax.text(c_flip, mid, str(r["flips"]), ha="right", va="center_baseline", fontsize=FS_SMALL, color=NEW, fontweight="bold")
            yy += unit
        yy += sep
    yy += 0.18
    ax.text(0, yy - 0.05, f"Mean of {len(R.ids)}", ha="left", va="baseline", fontsize=FS_SMALL, fontweight="bold", color=MUTED)
    ax.plot([0, lab + gap + 8 * cw], [yy] * 2, color=RULE, lw=0.8)
    for r in ("old", "mid", "new"):
        bold = "bold" if r == "new" else "normal"
        ax.text(lab - 0.07, yy + unit / 2 + 0.02, f"nomos {NAME[r]}", ha="right", va="center_baseline", fontsize=FS, color=TONE[r], fontweight=bold)
        for m, _, x0, rel in cols:
            ax.text(x0 + cw / 2, yy + unit / 2 + 0.02, f"{R.mean(r, m):.{2 if rel else 4}f}", ha="center", va="center_baseline",
                    fontsize=7.4 if rel else 7.0, color=TONE[r], fontweight=bold)
        yy += unit
    moved = [c for c, v in change.items() if v and c not in tiny]
    assert sorted(moved) == [(BMMC, "epr"), (BMMC, "wR_epr")] and change[BMMC, "wR_epr"] > 0 > change[BMMC, "epr"]
    assert all(R.before[BMMC][m] == R.run["new"]["per_dataset"][BMMC][m] for m in ("epr", "wR_epr", "wT_epr"))
    most = max(100 * abs(R.v("new", k, m) / R.v("mid", k, m) - 1) for k, m in tiny)
    same, (a, b), (c, e) = len(change) - len(tiny) - len(moved), *([R.v(r, BMMC, m) for r in ("mid", "new")] for m in ("wR_epr", "epr"))
    pg.title(x, y - 0.82, "D", "Scores match v2.6.0 except on bone marrow; a CPU and a GPU agree on every call",
             f"Left: {same} of {len(change)} scores are the same to four decimals (=) and {len(tiny)} move by under {np.ceil(100 * most) / 100:.2f}% (<0.1). On bone marrow, double precision brings back the",
             f"early precision of v2.5.0: {a:.2f} to {b:.2f} per regulator, {c:.2f} to {e:.2f} overall. Right: difference in link weights, the largest and the overall (relative).",
             "Dashed: rounding step of double and of single precision.")
    return y + H


def make_fig1(R):
    pg = Page(9.0, 15.42)
    x, n_inc = 0.14, len(R.d["evaluated_incumbents"])
    pg.text(x, 0.3, f"nomos {NAME['new']}: PyTorch removed, accuracy kept on {len(R.ids)} open benchmarks", fontsize=13, fontweight="bold")
    pg.key(x + 0.01, 0.56, [(m_new, f"nomos {NAME['new']}", NEW), (m_mid, f"nomos {NAME['mid']}", MID_TXT), (m_old, f"nomos {NAME['old']}", OLD_TXT),
                            (m_inc, f"Best incumbent on each dataset (of {n_inc}; some timed out)", INC_TXT)])
    bottom = fig1_datasets(pg, R, x, 1.52)
    y2, left = bottom + 1.42, 3.55
    b = fig1_direction(pg, R, x, y2, left)
    c = fig1_headline(pg, R, x + left + 0.2, y2 + 0.15, pg.w - 2 * x - left - 0.2)
    d = fig1_same(pg, R, x, max(b + 0.42, c) + 1.22, pg.w - 2 * x)
    assert d < pg.h - 0.05, (b, c, d, pg.h)
    return pg.fig


# ---------------------------------------------------------------- figure 2

ROW_H = 0.185
PINK, PINK_TXT = "#F5D5D0", "#8E1F16"
PAIR = ("mid", "new")
TAG = {"mid": "v2_6_0", "new": "v2_8_0"}


def nice(n):
    return f"{n:,}"


class Table:
    """Rows of colored cells, placed in inches; y is the top of the first row."""

    def __init__(self, pg, x, y, w, h):
        self.ax, self.w, self.h, self.x, self.y = pg.canvas(x, y, w, h), w, h, x, y

    def cell(self, x, y, w, text, state, h=ROW_H, size=7.6):
        """state: good, partly (some true links missed), bad, or none (not run)."""
        if state == "none":
            self.ax.plot([x + w / 2 - 0.04, x + w / 2 + 0.04], [y + h / 2] * 2, color=RULE, lw=0.9)
            return
        fill, tone = {"good": (CLEAR, NEW), "partly": (PINK, PINK_TXT), "bad": (BAD, "white")}[state]
        self.ax.add_patch(Rectangle((x + 0.01, y + 0.01), w - 0.02, h - 0.02, fc=fill, ec="none"))
        self.ax.text(x + w / 2, y + h / 2, text, ha="center", va="center_baseline", fontsize=size, color=tone,
                     fontweight="bold" if state == "bad" else "normal")

    def false(self, x, y, w, n, **kw):
        self.cell(x, y, w, "" if n is None else nice(n), "none" if n is None else "bad" if n else "good", **kw)

    def label(self, x, y, text, **kw):
        kw = {"ha": "right", "fontsize": FS, "color": INK, **kw}
        self.ax.text(x, y + ROW_H / 2, text, va="center_baseline", **kw)

    def head(self, x, y, text, **kw):
        kw = {"ha": "center", "fontsize": FS_SMALL, "color": MUTED, **kw}
        for i, line in enumerate(reversed(text.split("\n"))):
            self.ax.text(x, y - 0.05 - 0.125 * i, line, va="baseline", **kw)

    def version(self, x, y, run, extra=""):
        self.head(x, y, NAME[run] + extra, fontsize=FS, fontweight="bold", color=TONE[run])

    def change(self, x, y, a, b, digits, size=FS_SMALL):
        """Old value, arrow, new value: navy when the new one is lower as printed, red when higher."""
        s, t = (fixed(v, digits) for v in (a, b))
        color = INK if s == t else BAD if float(t) > float(s) else NEW
        s, t = (nice(int(v)) if digits == 0 else v for v in (s, t))
        self.label(x, y, "\u2192", ha="center", color=MUTED, fontsize=size)
        self.label(x - 0.09, y, s, color=MID_TXT, fontsize=size)
        self.label(x + 0.09, y, t, ha="left", fontsize=size, fontweight="bold", color=color)


def fig2_cpu(pg, R, x, y, w, unit=0.225):
    """A: peak memory and time of the same CPU fits, on the same kind of machine, in both versions."""
    names = {"dream4_net1": "DREAM4 network 1", "dream5_net1": "DREAM5 network 1", "dream5_net3": f"DREAM5, {ECOLI}", "synth_10k_2k": "Data with no links",
             "papalexi_hvg": "Papalexi, THP-1", "norman_hvg": "Norman, K562", "synth_150k_2k": "Data with no links", "frangieh_hvg": "Frangieh, melanoma"}
    cohorts = R.d["matched_cpu_16vcpu_c3d"]["cohorts"]
    assert set(cohorts) == set(names)
    rows = sorted(cohorts.items(), key=lambda r: (r[1]["n"], r[1]["g"]))
    pairs = [(v[TAG["mid"]], v[TAG["new"]]) for _, v in rows]
    assert all(a.get("calls") == b.get("calls") for a, b in pairs)
    h = len(rows) * unit
    T = Table(pg, x, y, w, h)
    at = lambda i: (i + 0.5) * unit - ROW_H / 2
    for i, (k, v) in enumerate(rows):
        T.label(1.36, at(i), names[k])
        T.label(2.5, at(i), f"{nice(v['n'])} \u00d7 {nice(v['g'])}", color=MUTED, fontsize=FS_SMALL)
    T.head(2.5, 0, "Cells \u00d7 genes", ha="right")
    blocks = [("vmhwm_mib", 2.62, 1.22, (105, 26000), [200, 2000, 20000], "Peak memory (MiB, log scale)", "Less memory", "MiB", lambda v: nice(round(v))),
              ("total_s", 5.48, 1.08, (0.4, 520), [1, 10, 100], "Time, start to finish (s, log scale)", "Speed-up", "Seconds", lambda v: fixed(v, 2 if v < 10 else 1))]
    gains = {}
    for field, x0, aw, lim, ticks, label, gain, unit_name, fmt in blocks:
        ax = pg.axes(x + x0, y, aw, h)
        ax.set_xscale("log"); ax.set_xlim(*lim); ax.set_ylim(len(rows), 0); bare_y(ax)
        gains[field] = [a[field] / b[field] for a, b in pairs]
        for i, (a, b) in enumerate(pairs):
            ax.plot([b[field], a[field]], [i + 0.5] * 2, color=NEW, lw=2.4, alpha=0.32, solid_capstyle="butt", zorder=2)
            m_mid(ax, a[field], i + 0.5); m_new(ax, b[field], i + 0.5)
            cx = x0 + aw + 0.52
            T.label(cx, at(i), "\u2192", ha="center", color=MUTED, fontsize=FS_SMALL)
            T.label(cx - 0.08, at(i), fmt(a[field]), color=MID_TXT, fontsize=FS_SMALL)
            T.label(cx + 0.08, at(i), fmt(b[field]), ha="left", color=NEW, fontweight="bold", fontsize=FS_SMALL)
            T.label(cx + 1.0, at(i), times(a[field], b[field]), color=NEW, fontweight="bold")
        T.head(x0 + aw + 1.52, 0, gain, ha="right"); T.head(x0 + aw + 0.52, 0, unit_name)
        log_ticks(ax.xaxis, ticks, lambda v: nice(round(v))); ax.set_xlabel(label, labelpad=3)
    gains["fit_s"] = [a["fit_s"] / b["fit_s"] for a, b in pairs]
    for i, (a, b) in enumerate(pairs):
        T.label(w, at(i), times(a["fit_s"], b["fit_s"]), color=INK, fontsize=FS_SMALL)
    T.head(w, 0, "Fit alone", ha="right")
    m, t, f = (gains[k] for k in ("vmhwm_mib", "total_s", "fit_s"))
    flat = [k for (k, _), v in zip(rows, m) if v < 1.03]
    assert min(m) > 1 and min(t) > 2 and min(f) > 1 and flat == ["norman_hvg", "frangieh_hvg"]
    pg.title(x, y - 0.66, "A", f"On a CPU, runs finish {min(t):.1f} to {max(t):.1f} times faster and use up to {max(m):.1f} times less memory",
             "Both versions on the same kind of machine (AMD, 16 virtual cores), one run each, v2.8.0 with PyTorch absent. Start to finish includes loading;",
             f"the fit alone is {min(f):.1f} to {max(f):.1f} times faster. On the two largest real sets memory barely changes ({100 * (1 - 1 / m[[k for k, _ in rows].index('norman_hvg')]):.0f}% and {100 * (1 - 1 / m[[k for k, _ in rows].index('frangieh_hvg')]):.0f}% less).")
    return y + h


def fig2_gpu(pg, R, x, y, w, unit=0.215):
    """B: host and GPU memory, and fit time, of the same fits on one GPU in both versions."""
    d = R.d["matched_gpu_same_l4_and_l40s_scaling"]
    names = {"cold_dream4": "DREAM4 network 1", "dream5_net1": "DREAM5 network 1", "open_bmmc": "NeurIPS, bone marrow", "open_frangieh": "Frangieh, melanoma",
             "scale_100k": "100k cells \u00d7 2,000 genes", "scale_1m": "1M cells \u00d7 2,000 genes", "wide_5k_36k": "5k cells \u00d7 36,601 genes"}
    groups = [("NVIDIA L4 GPU", d["l4"]), ("NVIDIA L40S GPU", d["l40s"])]
    assert set(d) == {"l4", "l40s"} and set(d["l4"]) == set(names) and set(d["l40s"]) < set(names)
    slots, pos = [], 0.0
    for name, g in groups:
        slots.append((pos, name, None)); pos += 1
        for k in names:
            if k in g:
                slots.append((pos, names[k], g[k])); pos += 1
        pos += 0.3
    h = (pos - 0.3) * unit
    T = Table(pg, x, y, w, h)
    lab, x0, aw = 1.62, 1.74, 1.3
    ax = pg.axes(x + x0, y, aw, h)
    ax.set_xlim(0, 19000); ax.set_ylim(h / unit, 0); bare_y(ax)
    cols = [("Host RAM", "host_mib", 3.67), ("GPU memory", "vram_mib", 4.68), ("Both", "combined_mib", 5.73)]
    for name, _, cx in cols:
        T.head(cx, 0.86 * unit, name)
    for name, cx in (("Less memory", 7.27), ("Speed-up", w)):
        T.head(cx, 0.86 * unit, name, ha="right")
    T.head(7.82, 0.86 * unit, "Fit time (s)")
    T.head(4.68, 0.86 * unit - 0.17, "Peak memory (MiB)", fontweight="bold")
    T.ax.plot([3.14, 6.26], [0.86 * unit - 0.17] * 2, color=RULE, lw=0.8)
    for p, name, r in slots:
        yy = (p + 0.5) * unit - ROW_H / 2
        if r is None:
            T.label(0, yy, name, ha="left", fontsize=FS_SMALL, fontweight="bold", color=MUTED)
            continue
        a, b = r[TAG["mid"]], r[TAG["new"]]
        assert a["calls"] == b["calls"]
        T.label(lab, yy, name)
        for off, v, color in ((0.29, a, MID), (0.71, b, NEW)):
            ax.barh(p + off, v["host_mib"], height=0.36, color=color, zorder=2)
            ax.barh(p + off, v["vram_mib"], left=v["host_mib"], height=0.36, facecolor=mix(color, 0.3), edgecolor=color, linewidth=0.7, zorder=2)
        for _, f, cx in cols:
            T.change(cx, yy, a[f], b[f], 0)
        T.label(6.76, yy, times(a["combined_mib"], b["combined_mib"]), color=NEW, fontweight="bold", fontsize=FS_SMALL)
        T.label(7.27, yy, f"{(a['combined_mib'] - b['combined_mib']) / GiB:.2f} GiB", color=INK, fontsize=7.2)
        T.change(7.82, yy, a["fit_s"], b["fit_s"], 1 if a["fit_s"] >= 10 else 2)
        T.label(w, yy, times(a["fit_s"], b["fit_s"]), color=NEW if b["fit_s"] < a["fit_s"] else BAD, fontweight="bold", fontsize=FS_SMALL)
    ax.set_xticks([0, 8000, 16000]); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: nice(int(v))))
    ax.set_xlabel("Peak memory (MiB)", labelpad=3)
    kx = x + x0
    for color, fill, text, dx in ((NEW, NEW, "host RAM", 0.0), (NEW, mix(NEW, 0.3), "GPU memory", 0.72)):
        k = pg.axes(kx + dx, y + 0.86 * unit - 0.14, 0.12, 0.09)
        k.set(xlim=(0, 1), ylim=(0, 1)); k.axis("off"); k.add_patch(Rectangle((0.04, 0.04), 0.92, 0.92, fc=fill, ec=color, lw=0.7))
        pg.text(kx + dx + 0.17, y + 0.86 * unit - 0.05, text, fontsize=7.2, color=INK)
    runs = [(k, g[k][TAG["mid"]], g[k][TAG["new"]]) for _, g in groups for k in g]
    assert all(b["combined_mib"] < a["combined_mib"] and b["host_mib"] < a["host_mib"] for _, a, b in runs)
    assert all(a["calls"] == 0 for k, a, _ in runs if k.startswith(("scale", "wide")))
    wide, big = d["l4"]["wide_5k_36k"], d["l40s"]["scale_1m"]
    slow = wide[TAG["new"]]["fit_s"] / wide[TAG["mid"]]["fit_s"]
    most = max(runs, key=lambda r: r[1]["combined_mib"] - r[2]["combined_mib"])
    more = [k for k, a, b in runs if b["vram_mib"] > a["vram_mib"]]
    assert most[1] is wide[TAG["mid"]] and more == ["scale_100k"] and slow > 2
    less = {f: max(a[f] / b[f] for _, a, b in runs) for f in ("host_mib", "vram_mib")}
    pg.title(x, y - 0.88, "B", f"On the same GPU, every run needs less memory; the widest data take {slow:.1f} times longer",
             f"One run each, with the same number of calls in both versions. Host RAM is up to {less['host_mib']:.1f} times lower and GPU memory up to {less['vram_mib']:.1f} times.",
             f"The widest data save most ({(most[1]['combined_mib'] - most[2]['combined_mib']) / GiB:.2f} GiB) but take longer, as v2.8.0 stays in double precision where v2.6.0 fell back to single.",
             f"1M cells fit in {big[TAG['new']]['fit_s']:.1f} s on an L40S. Rows named by size are data with no links, and give no false calls. Red: worse than v2.6.0.")
    return y + h


def mix(color, share):
    """The color mixed with white; the share is how much of the color is left."""
    return tuple(1 - share * (1 - c) for c in to_rgb(color))


def first_ints(text):
    return tuple(int(v) for v in text.split(" ")[0].split("/"))


def core_nulls(R):
    """Row label, what was tested in one run, false calls in both versions (the worst format, size, draw or order)."""
    tests = [("Depth rises 10-fold across cells", ["c1_depth_ramp_10x_raw", "c1_depth_ramp_10x_norm_log1p", "c1_depth_ramp_10x_binary_01"]),
             ("Half the cells at one-third depth", ["c1_thinning_5050_3x_raw", "c1_thinning_5050_3x_norm_log1p", "c1_thinning_5050_3x_binary_01"]),
             ("Every cell at equal depth", ["c1_equal_depth_simplex_raw", "c1_equal_depth_simplex_norm_log1p"]),
             ("Real Norman depths, 3 draws", ["c1_norman_full11855_dp_raw"]),
             ("Random, 4,000 to 20,000 cells", ["c5_ladder_nb_4000x2000", "c5_ladder_nb_10000x2500", "c5_ladder_nb_20000x2500"]),
             ("Random, 36,601 genes", ["c5_wide_36601_counts"]),
             ("Sham perturbation, both orders", ["c4_role_swap_null"])]
    mid, new = R.run["mid"]["null_guards"], R.d["null_guards_17_of_17_and_cpu_parity"]
    rows, used = [], set()
    for name, keys in tests:
        got, now = [], []
        for k in keys:
            got += [first_ints(t) for t in (mid[k].values() if isinstance(mid[k], dict) else [mid[k]])]
            v = new[k]
            if isinstance(v, dict) and "fp" in v:
                assert v["tested"] == got[-1][1]
                now += [v["fp"], *v.get("seeds", [])]
            else:
                now += list(v.values()) if isinstance(v, dict) else [v]
        size = {g[1] for g in got}
        assert len(size) == 1 or name.startswith("Random"), name
        used |= set(keys)
        rows.append((name, f"{max(size)} regulators" if name.startswith("Sham") else nice(max(size)), {"mid": max(g[0] for g in got), "new": max(now)}))
    assert set(new) - set(mid) == {"dream5_net1_stability"} and len(set(mid) - used) == 3
    gpu, cpu = R.d["matched_gpu_same_l4_and_l40s_scaling"], R.d["matched_cpu_16vcpu_c3d"]["cohorts"]
    big = [g[k] for g in gpu.values() for k in g if k.startswith(("scale", "wide"))]
    small = [v for k, v in cpu.items() if k.startswith("synth")]
    for name, runs in (("Panel B data with no links", big), ("Panel A data with no links, CPU", small)):
        rows.append((name, f"{len(runs)} runs", {r: max(v[TAG[r]]["calls"] for v in runs) for r in PAIR}))
    return rows, len(used)


def fig2_core(pg, R, x, y, w):
    """C: false calls where no links exist, calls that change on a rerun, and the shrinkage weight that is now derived."""
    lab, cw = 2.32, 0.5
    (rows, n_core), new = core_nulls(R), R.d["null_guards_17_of_17_and_cpu_parity"]
    mid, d5, s5 = R.run["mid"]["null_guards"], R.prev["nonvacuous_dream5_net1_c2_c3"], new["dream5_net1_stability"]
    again = ["c2_row_shuffle_papalexi", "c2_col_shuffle_papalexi", "c3_5seed_papalexi"]
    assert all(mid[k].startswith("flips=0/") for k in again[:2]) and mid[again[2]].startswith("calls=[0, 0, 0, 0, 0]") and new[again[2]]["calls"] == [0] * 5
    parity = R.d["cpu_vs_native_cuda_fp64_parity_13_of_13"]["per_dataset"]
    flips = [("DREAM5 net 1, shuffled", {"mid": max(d5["row_flips"], d5["col_flips"]), "new": s5["row_col_shuffle_flips"]}),
             ("Papalexi, shuffled or 5 seeds", {"mid": 0, "new": max(new[k]["flips"] for k in again[:2])}),
             (f"CPU or GPU, {len(parity)} benchmarks", {"mid": None, "new": sum(v["flips"] for v in parity.values())})]
    gap, sep = 0.42, 0.07
    y2 = len(rows) * ROW_H + sep + gap
    y3 = y2 + (len(flips) + 1) * ROW_H + 0.62
    T = Table(pg, x, y, w, y3 + 4 * ROW_H)
    cx = [lab, lab + cw]
    for c, run in zip(cx, PAIR):
        T.version(c + cw / 2, 0, run)
    T.head(w, 0, "Links tested", ha="right")
    for i, (name, size, out) in enumerate(rows):
        yy = i * ROW_H + sep * (i >= len(rows) - 2)
        T.label(lab - 0.08, yy, name)
        for c, run in zip(cx, PAIR):
            T.false(c, yy, cw, out[run])
        T.label(w, yy, size, fontsize=FS_SMALL, color=MUTED)
    T.ax.text(0, y2 - 0.07, "Calls that change when the same data are run again", va="baseline", fontsize=FS_SMALL, fontweight="bold", color=MUTED)
    for i, (name, vals) in enumerate(flips):
        T.label(lab - 0.08, y2 + i * ROW_H, name)
        for c, run in zip(cx, PAIR):
            T.false(c, y2 + i * ROW_H, cw, vals[run])
    T.label(w, y2 + ROW_H, nice(first_ints(mid[again[0]].split("=")[1])[1]), fontsize=FS_SMALL, color=MUTED)
    T.label(lab - 0.08, y2 + len(flips) * ROW_H, "DREAM5 net 1, calls in each of 5 seeds", color=MUTED, fontsize=FS_SMALL)
    for c, calls in zip(cx, (d5["calls_5seeds"], s5["seeds5_calls"])):
        assert len(set(calls)) == 1 and calls[0] > 0 and len(calls) == 5
        T.label(c + cw / 2, y2 + len(flips) * ROW_H, nice(calls[0]), ha="center", fontsize=7.6, color=MUTED)
    assert not any(v for r in rows for v in r[2].values()) and not any(v for f in flips for v in f[1].values())

    k0 = R.d["minimax_k0_sweep"]
    by, c3, n = k0["multipliers"], (w - lab) / 3, k0["two_parent_n_true"]
    assert list(by) == ["0.5", "1.0", "2.0"] and k0["open_hand_set_sensitive_constants"] == 0 < R.prev["constant_sensitivity_all13"]["open_sensitive_constants"]
    T.ax.text(0, y3 - 0.24, "Shrinkage weight, set by hand in v2.6.0 and now computed", va="baseline", fontsize=FS_SMALL, fontweight="bold", color=MUTED)
    for j, (v, text) in enumerate(zip(by.values(), ("Half", "As computed", "Twice"))):
        T.head(lab + (j + 0.5) * c3, y3, text, fontsize=7.4)
        T.false(lab + j * c3, y3, c3, v["hub_3seeds_fp"]); T.false(lab + j * c3, y3 + ROW_H, c3, v["raw_fp_total"] + v["log1p_fp_total"])
        for i, f in enumerate(("raw", "log1p")):
            T.cell(lab + j * c3, y3 + (2 + i) * ROW_H, c3, f"{v[f + '_tp_mean']:.1f}", "partly")
    for i, text in enumerate(("False calls, shared hub, 3 seeds", "False calls, planted links, 5 seeds", f"Mean found of {n}, raw counts", f"Mean found of {n}, log counts")):
        T.label(lab - 0.08, y3 + i * ROW_H, text)
    tests = R.d["tests_clean_no_torch"]
    assert not tests["failed"]
    for i, line in enumerate(("No sensitive constant is set by hand any more. With PyTorch absent, all",
                              f"{tests['passed']} software tests pass ({tests['skipped_torch_interop']} more need PyTorch and are skipped).")):
        T.ax.text(0, T.h + 0.2 + 0.155 * i, line, va="baseline", fontsize=FS_SMALL, color=MUTED, clip_on=False)
    pg.title(x, y - 0.82, "C", "No false calls in the core null tests, no unstable calls",
             "Links called where none exist (sham: regulators whose weights shift),",
             "the worst of each row. The first seven rows and the Papalexi reruns, which",
             f"make no calls, are the {n_core + len(again)} core checks, on a GPU. \u2013: no result.")
    return y + T.h + 0.36


def fig2_signed(pg, R, x, y, w):
    """D: false calls on perturbation data transformed so that values can be negative, and planted links found."""
    new, old = R.d["signed_arm_depth"], R.prev["paired_signed_arm_depth_l4"]
    low, fresh, planted = new["low_L400"], old["unseen_10seeds_818_827"], new["planted_clr_5seeds_tp_fp"]
    assert low == old["low_L400_seed42"]["v260"] and new["std_L2000_null_24configs_fp"] == old["std_L2000_24nulls_fp"]["v260"]
    assert new["unseen10_60configs_fp"] == sum(v["v260_total"] for v in fresh.values()) == sum(v["v260_total"] for k, v in fresh.items() if "zscore" in k)
    assert planted == old["unseen_5seeds_planted_clr_818_822"]["v260"] and not any(fp for _, fp in planted)
    assert len(fresh) * 10 == 60 and not any(k.startswith("pearson") for k in fresh)
    kinds = [("clr", "CLR"), ("row_centered_lp", "Zero-mean"), ("per_cell_zscore_lp", "Cell z-score"), ("pearson", "Pearson")]
    depth = [("0.5", "0.5\u00d7"), ("2.0", "2\u00d7")]
    assert set(low) == {f"{k}_r{r}" for k, _ in kinds for r, _ in depth}
    lab = 1.72
    cw, y2 = (w - lab) / 4, 4 * ROW_H + 0.4
    T = Table(pg, x, y, w, y2 + ROW_H)
    for j, (key, name) in enumerate(kinds):
        T.head(lab + (j + 0.5) * cw, 0, name, fontsize=7.4)
        for i, (r, _) in enumerate(depth):
            T.false(lab + j * cw, i * ROW_H, cw, low[f"{key}_r{r}"])
    for i, (_, q) in enumerate(depth):
        T.label(lab - 0.08, i * ROW_H, f"400 UMI, {q} depth")
    T.label(lab - 0.08, 2 * ROW_H, "2,000 UMI, 24 tests"); T.false(lab, 2 * ROW_H, 4 * cw, new["std_L2000_null_24configs_fp"])
    T.label(lab - 0.08, 3 * ROW_H, "\u2026 ten new seeds, 60 tests"); T.false(lab, 3 * ROW_H, 3 * cw, new["unseen10_60configs_fp"]); T.false(lab + 3 * cw, 3 * ROW_H, cw, None)
    c2 = (w - lab) / len(planted)
    T.label(lab - 0.08, y2, f"CLR links found of {R.planted}")
    for j, (tp, _) in enumerate(planted):
        T.head(lab + (j + 0.5) * c2, y2, f"seed {j + 1}", fontsize=7.4)
        T.cell(lab + j * c2, y2, c2, str(tp), "good" if tp == R.planted else "partly")
    clr, hits, n = [low[f"clr_r{r}"] for r, _ in depth], sum(tp for tp, _ in planted), R.planted * len(planted)
    assert min(clr) > 100 and not any(v for k, v in low.items() if not k.startswith("clr"))
    pg.title(x, y - 0.82, "D", "Signed perturbation data: CLR still fails at 400 UMI per cell",
             "Top: false calls with no true effects, one group having less or more depth.",
             f"Bottom: planted links found at 2,000 UMI, {hits} of {n} with none false. All",
             f"counts match v2.6.0, where z-scores gave all {new['unseen10_60configs_fp']} calls on new seeds.")
    return y + T.h


def fig2_hidden(pg, R, x, y, w):
    """E: links called because a hidden factor or shared programs move genes together, and large regulons missed."""
    old, new = R.prev["paired_hidden_factor_original_l4"], R.d["paired_hidden_factor_original_l4"]
    rank = {"mid": R.prev["paired_shared_programs_rank_l4"], "new": R.d["shared_programs_k3_to_k24"]}
    assert set(old) == set(new) and set(rank["mid"]) == set(rank["new"])
    other = [k for k in new if old[k] != new[k]] + [k for k, v in new["narrow_factors"].items() if v != old["narrow_factors"][k]]
    assert other == ["narrow_factors", "g480_n3000_k84"]  # the only counts here that differ between the versions
    broad = new["broad_confounder_raw_cp10k_log1p_total_fp"] + new["gauss_1factor_3k_40k_20runs_total_fp"] + sum(new["binary_2state_counts"]) + sum(new["polish_a_G34_k14"])
    narrow = [("{2} of {0} genes".format(*(part[1:] for part in k.split("_"))), v) for k, v in new["narrow_factors"].items()]
    lab, cw, x1 = 1.2, 0.33, 2.36  # the last is where the right-hand strips start
    regulon = {int(k[1:]): v for k, v in new["dense_target_true_regulon"].items()}
    assert not any(v["fp"] for v in regulon.values())
    strips = [("Gaussian: genes driven, of 180", [(k[1:], v) for k, v in new["small_module_k_gauss"].items()]),
              ("Sparse: programs, gene share", [("{}, {}%".format(*k[1:].split("_f")), v) for k, v in new["sparse_programs"].items()]),
              ("Dense: programs, worst of 3", [(k[1:], max(v)) for k, v in rank["new"].items()]),
              ("One regulator: found, out of", [(str(n), v["tp"]) for n, v in regulon.items()])]
    step = 0.56
    T = Table(pg, x, y, w, 4 * step - 0.09)
    for j, (key, name) in enumerate((("raw", "Raw"), ("cp10k", "CP10k"), ("log1p", "Log"))):
        T.head(lab + (j + 0.5) * cw, 0, name)
        for i, (_, v) in enumerate(narrow):
            T.false(lab + j * cw, i * ROW_H, cw, v[key])
    for i, (name, _) in enumerate(narrow):
        T.label(lab - 0.08, i * ROW_H, name)
    T.head(lab - 0.08, 0, "Genes driven", ha="right")
    T.label(lab - 0.08, len(narrow) * ROW_H + 0.05, "30% or more"); T.false(lab, len(narrow) * ROW_H + 0.05, 3 * cw, broad)
    for s_, (name, items) in enumerate(strips):
        y0, c2 = s_ * step + 0.12, (w - x1) / len(items)
        T.ax.text(x1, y0 - 0.17, name, va="baseline", fontsize=FS_SMALL, color=INK)
        for j, (head, n) in enumerate(items):
            T.head(x1 + (j + 0.5) * c2, y0 + 0.02, head, fontsize=7.2)
            if s_ < 3:
                T.false(x1 + j * c2, y0, c2, n)
            else:
                T.cell(x1 + j * c2, y0, c2, str(n), "good" if n == int(head) else "partly" if n else "bad")
    dense, k84 = sum(rank["new"]["K24"]), old["narrow_factors"]["g480_n3000_k84"]
    assert dense == sum(map(sum, rank["new"].values())) > 0 == sum(map(sum, rank["mid"].values())) == broad
    miss = min(n for n, v in regulon.items() if v["tp"] < 0.1 * n)
    assert all(v["tp"] == n for n, v in regulon.items() if n < miss) and all(v["tp"] < 0.1 * n for n, v in regulon.items() if n >= miss)
    pg.title(x, y - 0.98, "E", "Narrow hidden factors still cause false calls, as in v2.6.0",
             "Left: one hidden factor drives a regulator and the genes listed. The",
             f"v2.6.0 release reported the same counts but for {k84['cp10k']} and {k84['log1p']} at 84 genes",
             f"and none with 24 dense programs (here {dense} in three draws). Bottom right:",
             f"nearly all links are missed when one regulator has {miss} targets or more.")
    return y + T.h


def fig2_real_calls(pg, R, x, y, w, unit=0.215):
    """F: links called on the benchmarks, and the share the reference network does not hold."""
    keys = sorted((k for k in R.ids if R.v("new", k, "fdr_calls")), key=lambda k: R.v("new", k, "fdr_fdp"))
    assert keys and all(R.v("new", k, f) == R.v("mid", k, f) for k in R.ids for f in ("fdr_calls", "fdr_fdp"))
    lab, num = 1.42, 0.66
    pw = w - lab - num
    ax = pg.axes(x + lab, y, pw, len(keys) * unit); ax.set_xlim(0, 1); ax.set_ylim(len(keys), 0); bare_y(ax)
    tr = ax.get_yaxis_transform()
    for i, k in enumerate(keys):
        n, share = int(R.v("new", k, "fdr_calls")), R.v("new", k, "fdr_fdp")
        out = round(share * n)
        assert abs(share * n - out) < 1e-3 * n
        ax.plot(wilson(out, n), [i + 0.5] * 2, color=NEW, lw=1.0, zorder=3.5)
        m_mid(ax, out / n, i + 0.5); m_new(ax, out / n, i + 0.5)
        ax.text(-0.09 / pw, i + 0.5, R.short(k), transform=tr, ha="right", va="center_baseline", fontsize=FS_SMALL)
        ax.text(1 + num / pw, i + 0.5, f"{out} of {n}", transform=tr, ha="right", va="center_baseline", fontsize=FS_SMALL, color=NEW, fontweight="bold")
    ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "50%", "100%"])
    ax.set_xlabel("Called links not in the reference (95% CI)", labelpad=2)
    most = sum(R.v("new", k, "fdr_fdp") > 0.5 for k in keys)
    pg.title(x, y - 0.74, "F", "Called links: most are not in the reference",
             f"True on {most} of the {len(keys)} benchmarks with calls among the pairs the reference",
             f"covers; the other {len(R.ids) - len(keys)} have none there. References are incomplete. Both",
             "versions give the same counts.")
    return y + len(keys) * unit


def fig2_norman(pg, R, x, y, w, unit=0.225):
    """G: predicting held-out double perturbations on Norman 2019, same data and split for both versions."""
    d = R.d["paired_norman2019_4mode"]
    add = d["additive_sum_of_singles"]
    rows = [("Controls only", "ctrl_only"), ("With single perturbations", "ctrl_singles_nofdr"),
            ("\u2026 with error control", "ctrl_singles_fdr"), ("\u2026 on raw counts", "raw")]
    run = {k: (d[k][TAG["mid"]], d[k][TAG["new"]]) for _, k in rows}
    assert all(a[f] == b[f] for a, b in run.values() for f in ("all_r", "top20_r")) and all(a.get("calls") == b.get("calls") for a, b in run.values())
    lab, aw, gap, cs = 1.5, 0.86, 0.14, w - 0.39
    h = len(rows) * unit
    T = Table(pg, x, y, w, h)
    at = lambda i: (i + 0.5) * unit - ROW_H / 2
    for i, (name, k) in enumerate(rows):
        T.label(lab - 0.08, at(i), name, fontsize=FS_SMALL)
        T.change(cs, at(i), run[k][0]["s"], run[k][1]["s"], 1)
    T.head(cs, 0, "Time (s)")
    for j, (f, name) in enumerate((("all_r", "All genes"), ("top20_r", "Top 20 genes"))):
        ax = pg.axes(x + lab + j * (aw + gap), y, aw, h)
        ax.set_xlim(0, 1); ax.set_ylim(len(rows), 0); bare_y(ax)
        ax.axvline(add[f], color=INC, lw=2.0, zorder=3)
        ax.text(1, -0.24, f"{name}", transform=ax.get_yaxis_transform(), ha="right", va="baseline", fontsize=FS_SMALL, color=MUTED)
        for i, (_, k) in enumerate(rows):
            v = run[k][1][f]
            assert v < add[f]
            m_mid(ax, v, i + 0.5); m_new(ax, v, i + 0.5)
            side = -1 if v > 0.5 else 1
            ax.annotate(fixed(v, 3), (v, i + 0.5), (6 * side, 0), textcoords="offset points", ha="right" if side < 0 else "left", va="center_baseline", fontsize=7.4, color=NEW, fontweight="bold")
        ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "0.5", "1"])
    pg.text(x + lab + aw + gap / 2, y + h + 0.32, "Correlation", ha="center", fontsize=FS)
    best = {f: max(b[f] for _, b in run.values()) for f in add}
    assert all(0 < add[f] - best[f] < 0.02 for f in add)
    pg.title(x, y - 0.98, "G", "Norman 2019: still just below simple addition",
             f"Predicted against measured change over {d['n_doubles']} held-out doubles, for",
             f"all {nice(d['n_genes'])} genes or the 20 that change most. Orange: adding the two",
             f"measured singles, {add['all_r']:.3f} and {add['top20_r']:.3f}. Both versions score the same and",
             f"make {nice(run['ctrl_singles_fdr'][1]['calls'])} calls with error control. Red: slower than v2.6.0.")
    return y + h


def cell_key(pg, x, y):
    """What the three cell colors of the tables below mean."""
    r = pg.fig.canvas.get_renderer()
    x = pg.text(x, y, "Cells in panels C to E:", fontsize=FS_SMALL, color=MUTED).get_window_extent(r).x1 / pg.fig.dpi + 0.14
    for fill, text in ((CLEAR, "no false calls, or every planted link found"), (PINK, "some planted links missed"), (BAD, "false calls, or no planted link found")):
        ax = pg.axes(x, y - 0.115, 0.24, 0.15)
        ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis("off"); ax.add_patch(Rectangle((0, 0), 1, 1, fc=fill, ec="none"))
        x = pg.text(x + 0.3, y, text, fontsize=FS_SMALL, color=INK).get_window_extent(r).x1 / pg.fig.dpi + 0.26


def make_fig2(R):
    pg = Page(9.0, 17.68)
    x, wl = 0.14, 4.2
    xr = x + wl + 0.3
    wr = pg.w - xr - 0.14
    pg.text(x, 0.3, f"nomos {NAME['new']} without PyTorch: CPU and GPU scaling, and calibration", fontsize=13, fontweight="bold")
    pg.key(x + 0.01, 0.56, [(m_new, f"nomos {NAME['new']}", NEW), (m_mid, f"nomos {NAME['mid']}", MID_TXT)])
    w = pg.w - 2 * x
    a = fig2_cpu(pg, R, x, 1.72, w)
    b = fig2_gpu(pg, R, x, a + 1.5, w)
    cell_key(pg, x, b + 0.76)
    top = b + 1.12
    c = fig2_core(pg, R, x, top + 0.82, wl)
    d = fig2_signed(pg, R, x, c + 1.3, wl)
    e = fig2_hidden(pg, R, xr, top + 0.98, wr)
    f = fig2_real_calls(pg, R, xr, e + 1.26, wr)
    g = fig2_norman(pg, R, xr, f + 1.8, wr)
    assert max(d, g + 0.4) < pg.h - 0.05, (d, g, pg.h)
    return pg.fig


# ---------------------------------------------------------------- main

FIGS = {"fig1_nomos_benchmark_plate": make_fig1, "fig2_nomos_scaling_calibration": make_fig2}


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--provenance", type=Path, default=here / "figures_v280_provenance.json",
                    help="benchmark results JSON (default: figures_v280_provenance.json beside this script)")
    ap.add_argument("--previous", type=Path, default=here / "figures_v260_provenance.json",
                    help="results JSON of the previous release (default: figures_v260_provenance.json beside this script)")
    ap.add_argument("--older", type=Path, default=here / "figures_v250_provenance.json",
                    help="results JSON of the release before that (default: figures_v250_provenance.json beside this script)")
    ap.add_argument("--out-dir", type=Path, default=here, help="where to write the plates (default: beside this script)")
    a = ap.parse_args()
    set_style()
    R = Results(a.provenance, a.previous, a.older)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for name, make in FIGS.items():
        fig = make(R)
        fig.savefig(a.out_dir / f"{name}.png", dpi=300)
        fig.savefig(a.out_dir / f"{name}.pdf", metadata={"CreationDate": None})
        plt.close(fig)
        print(f"wrote {name}.png and {name}.pdf")


if __name__ == "__main__":
    main()
