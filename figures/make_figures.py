#!/usr/bin/env python3
"""Draw the two NOMOS benchmark plates from the benchmark results stored beside this script.

Every plotted value, and every count, mean or win/loss total written on the plates, is
computed from those files. Headline totals are recomputed from the per-dataset rows and
checked against the stored summary before anything is drawn, and a title that states a
finding is checked against the numbers it rests on.

    python3 figures/make_figures.py

reads three files from the folder this script is in and writes the plates there:
figures_v2110_provenance.json (NOMOS as measured, on v2.11.0, and its paired runs with v2.9.0),
figures_v290_provenance.json (all eight v2.9.0 scores to four decimals) and
figures_v260_provenance.json (every incumbent's scores or timeouts, and the number of links
behind each direction score). --data-dir and --out-dir change the folders.

Writes fig1_nomos_benchmark_plate and fig2_nomos_scaling_calibration as 300-dpi PNG and
vector PDF. Needs matplotlib and numpy. Text is set in DejaVu Sans, which matplotlib
ships, so the same matplotlib version draws the same files on any machine.
"""
from __future__ import annotations

import argparse
import json
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

NEW, OLD, INC, REST = "#22337F", "#5B8DD6", "#E0921A", "#B4B9C2"
OLD_TXT, INC_TXT, BAD = "#2F62AD", "#8F5B08", "#B83227"
INK, MUTED, RULE, BAND, CLEAR = "#1E1E1E", "#565B64", "#C9CDD4", "#F4F5F8", "#E1E6F4"
PINK, PINK_TXT, ZONE, TRACK = "#F5D5D0", "#8E1F16", "#F7E3DF", "#E9EAEE"
FS, FS_SMALL, FS_TITLE = 8.4, 7.8, 9.8
TIE = 0.02  # an accuracy within 2% of the best incumbent counts as a tie
GiB = 1024  # MiB
TIME_LIMIT = 600  # seconds of wall time per dataset, set when the incumbents were run; not in the results files, which record only which runs reached it

GROUPS = [
    ("DREAM4, simulated", ["dream4_net1", "dream4_net2", "dream4_net3", "dream4_net4", "dream4_net5"]),
    ("DREAM5, simulated and microarray",
     ["dream5_net1_insilico", "dream5_net3_ecoli", "dream5_net4_scerevisiae"]),
    ("Single-cell and Perturb-seq",
     ["frangieh2021_melanoma_cite", "neurips2021_bmmc_multidonor", "replogle2022_k562_essential",
      "papalexi2021_thp1_eccite", "jackson2020_yeast_sc"]),
]
CELLS = GROUPS[2][1]
CRISPR = ["frangieh2021_melanoma_cite", "replogle2022_k562_essential", "papalexi2021_thp1_eccite"]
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
METHOD = {"CellOracleRidge": "Unguided Ridge"}  # plain L2 ridge regression, given no motif or chromatin prior; other methods are shown under their own names
BMMC, JACKSON, REPLOGLE = "neurips2021_bmmc_multidonor", "jackson2020_yeast_sc", "replogle2022_k562_essential"
FOLD = [("auprc_ratio", ("AUPRC",)), ("epr", ("overall",)), ("wR_epr", ("per", "regulator")), ("wT_epr", ("per", "target"))]
FRAC = [("dir_acc", ("Edge", "direction")), ("auroc", ("overall",)), ("wR_auroc", ("per", "regulator")), ("wT_auroc", ("per", "target"))]
SCORES = [m for m, _ in FOLD + FRAC]
RATIOS = [m for m, _ in FOLD]


# ---------------------------------------------------------------- data

class Results:
    def __init__(self, folder):
        d, p, o = (json.loads((Path(folder) / f"figures_v{v}_provenance.json").read_text()) for v in ("2110", "290", "260"))
        assert (d["version"], d["base_version"], p["version"]) == ("2.11.0", "2.9.0", "2.9.0")
        self.d, self.p = d, p
        self.name = {"new": "NOMOS", "old": "v" + d["base_version"]}
        self.full = {"new": "NOMOS", "old": f"NOMOS {self.name['old']}"}
        self.measured = "v" + d["version"]
        self.tag = {"new": "v2110", "old": "v290"}
        rows = d["open13_per_dataset"]
        self.run = {"new": {k: r["v2110"] for k, r in rows.items()}, "old": p["open13_per_dataset"]}
        self.inc, self.pairs = o["open_incumbents_batch1"], o["dir_n_pairs_all13"]
        self.ids = [k for _, ks in GROUPS for k in ks]
        self.real = [k for k in self.ids if k not in SIMULATED]
        for r in (*self.run.values(), self.inc, self.pairs):
            assert set(r) == set(self.ids)
        self._check(d, p, o)

    def v(self, run, key, metric):
        value = self.run[run][key][metric]
        if metric != "dir_acc":
            return value
        halves = 2 * self.pairs[key]  # a tied link counts as half right
        exact = round(value * halves) / halves
        assert abs(exact - value) < 1e-4, (run, key)  # stored to four decimals
        return exact if halves < 1e4 else value  # with more links than that, four decimals do not fix the count

    def moved(self, key, metric):
        """Change since the previous release, in the four decimals both are stored to."""
        return round(self.run["new"][key][metric], 4) - round(self.run["old"][key][metric], 4)

    def short(self, key):
        """Dataset name that reads alone, without its group."""
        return f"DREAM{key[5]} net {ROW[key].split(',')[0][-1]}" if key in SIMULATED else ROW[key]

    def mean(self, run, metric, keys=None):
        return float(np.mean([self.v(run, k, metric) for k in keys or self.ids]))

    def rivals(self, key, metric):
        """Score of every incumbent that finished on a dataset and has this score."""
        return {m: r[metric] for m, r in self.inc[key]["methods"].items() if r["status"] == "ok" and metric in r}

    def best(self, key, metric):
        """Names (more than one if they tie exactly) and score of the best incumbent."""
        scores = self.rivals(key, metric)
        top = max(scores.values())
        return sorted(m for m, s in scores.items() if s == top), top

    def outcome(self, key, metric, run="new"):
        """Win, tie or loss against the best incumbent; a tie is a difference within 2% (or 0.01)."""
        a, b = self.v(run, key, metric), self.best(key, metric)[1]
        tol = max(0.01, TIE * max(abs(a), abs(b)))
        return "win" if a - b > tol else "loss" if b - a > tol else "tie"

    def tally(self, metrics, run="new"):
        o = [self.outcome(k, m, run) for k in self.ids for m in ([metrics] if isinstance(metrics, str) else metrics)]
        return o.count("win"), o.count("tie"), o.count("loss")

    def _check(self, d, p, o):
        for r, summary in (("new", d["open13_summary"]["v2110"]), ("old", d["open13_summary"]["v290"]), ("old", p["open13_summary"])):
            for m in SCORES:
                assert abs(self.mean(r, m) - summary["mean_" + m]) < 2e-4, (r, m)
        s = d["open13_summary"]["v2110"]
        for m, field in (("epr", "wtl_epr_vs_best_inc"), ("auprc_ratio", "wtl_apr_vs_best_inc")):
            assert "/".join(map(str, self.tally(m))) == s[field], field
        rows = d["open13_per_dataset"]
        for k in self.ids:
            for m, value in rows[k]["v290"].items():  # the two files describe the same v2.9.0 run
                if m in SCORES:
                    assert abs(value - self.run["old"][k][m]) < (0.0051 if m in RATIOS else 0.00051), (k, m)
            who, score = self.best(k, "epr")
            assert rows[k]["best_incumbent_epr"] in [f"{fixed(score, 2)} ({m})" for m in who], k
            assert {r["status"] for r in self.inc[k]["methods"].values()} <= {"ok", "timeout"}
        methods = {frozenset(r["methods"]) for r in self.inc.values()}
        assert len(methods) == 1
        self.n_inc = len(next(iter(methods)))
        ended = [(m, r) for v in self.inc.values() for m, r in v["methods"].items()]
        self.timeouts = {m: sum(r["status"] == "timeout" for n, r in ended if n == m) for m in sorted(next(iter(methods)))}
        assert max(r["wall_sec"] for m, r in ended if r["status"] == "ok") < TIME_LIMIT
        gain = np.mean([self.v("new", k, "epr") - self.best(k, "epr")[1] for k in self.ids])
        assert abs(gain - s["mean_delta_epr_vs_best_inc"]) < 2e-4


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


def nice(n):
    return f"{n:,}"


def seconds(v):
    return fixed(v, 2 if v < 10 else 1)


def mib(v):
    return nice(int(fixed(v, 0)))


def some(n, one, many):
    return f"{n} {one if n == 1 else many}"


def listed(items):
    """a, b and c"""
    *first, last = map(str, items)
    return f"{', '.join(first)} and {last}"


def signed(x, digits=None):
    digits = (1 if abs(x) >= 1 else 2) if digits is None else digits
    s = f"{x:+.{digits}f}"
    return (s if float(s) else "0").replace("-", "\u2212")


def shift(d, digits):
    """A change; one that rounds to nothing keeps its sign, and only no change at all is 0."""
    return "0" if not round(d, 6) else f"{d:+.{digits}f}".replace("-", "\u2212")


def power(v):
    """A small number as 2.6 x 10^-11."""
    m, e = f"{v:.1e}".split("e")
    return f"{m} \u00d7 10$^{{\\minus {-int(e)}}}$"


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


def m_old(ax, x, y, s=54, **kw):
    ax.scatter(x, y, s=s, facecolor="none", edgecolor=OLD, linewidth=1.5, zorder=5.6, clip_on=False, **kw)


def m_inc(ax, x, y, s=150, **kw):
    """A tick taller than the other marks: the bar to beat."""
    ax.scatter(x, y, s=s, marker="|", color=INC, linewidth=2.4, zorder=5.4, clip_on=False, **kw)


def m_rest(ax, x, y, s=9, **kw):
    ax.scatter(x, y, s=s, color=REST, linewidth=0, zorder=2.5, clip_on=False, **kw)


MARK = {"new": m_new, "old": m_old}
TONE = {"new": NEW, "old": OLD_TXT, "inc": INC_TXT}
FILL = {"new": NEW, "old": OLD, "inc": INC}
SIDE = dict(va="center_baseline", fontsize=FS_SMALL)


def log_ticks(axis, ticks, fmt=lambda v: f"{v:g}"):
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(lambda v, _: fmt(v)))
    axis.set_minor_locator(NullLocator()); axis.set_minor_formatter(NullFormatter())


def bare_y(ax):
    ax.spines["left"].set_visible(False)
    ax.set_yticks([])


def mix(color, share):
    """The color mixed with white; the share is how much of the color is left."""
    return tuple(1 - share * (1 - c) for c in to_rgb(color))


def bars(pg, x, y, w, rows, unit, top, line=0):
    """Horizontal bars from zero; rows are (run, value, label), one unit apart. A label starts after the line, if its bar ends before it."""
    ax = pg.axes(x, y, w, len(rows) * unit)
    ax.set_xlim(0, top); ax.set_ylim(len(rows), 0); ax.set_yticks([]); ax.set_xticks([])
    ax.spines["bottom"].set_visible(False); ax.spines["left"].set_zorder(5)
    for i, (r, v, label) in enumerate(rows):
        ax.barh(i + 0.5, v, height=0.76, color=FILL[r], zorder=2)
        ax.annotate(label, (max(v, line if v > 0.7 * line else 0), i + 0.5), (3, 0), textcoords="offset points", color=TONE[r],
                    fontweight="bold" if r == "new" else "normal", annotation_clip=False, va="center_baseline", fontsize=7.4,
                    bbox=dict(fc="white", ec="none", pad=0.4), zorder=6)
    return ax


def measured_on(pg, R, x):
    """The version behind the NOMOS values, in small type at the foot of a plate."""
    pg.text(x, pg.h - 0.1, f"NOMOS values were measured on {R.measured}.", fontsize=7.2, color=MUTED)


# ---------------------------------------------------------------- figure 1

def fig1_means(pg, R, x, y, w, unit=0.2):
    """A: mean of each main score over all benchmarks: best incumbent, previous release, this release."""
    lab, gap = 1.12, 0.16
    cw = (w - lab) / 4
    T = pg.canvas(x, y, w, 3 * unit)
    for i, (r, name) in enumerate((("inc", "Best incumbent"), ("old", R.full["old"]), ("new", R.full["new"]))):
        T.text(lab - 0.08, (i + 0.5) * unit, name, ha="right", va="center_baseline", fontsize=FS, color=TONE[r], fontweight="bold" if r == "new" else "normal")
    top = {m: np.mean([R.best(k, m)[1] for k in R.ids]) for m in SCORES}
    for j, (m, name, sub, lim, ticks) in enumerate((("epr", "Early precision ratio", "fold over random", (0, 17.4), (0, 5, 10, 15)),
                                                    ("auprc_ratio", "AUPRC ratio", "fold over random", (0, 12.3), (0, 4, 8, 12)),
                                                    ("auroc", "AUROC", "axis starts at chance", (0.5, 0.8), (0.5, 0.6, 0.7, 0.8)),
                                                    ("dir_acc", "Edge direction", "axis starts at chance", (0.5, 0.8), (0.5, 0.6, 0.7, 0.8)))):
        x0, d = lab + j * cw, 2 if m in RATIOS else 4
        aw = cw - gap - (0.84 if d == 2 else 0.96)
        val = {"inc": top[m], "old": R.mean("old", m), "new": R.mean("new", m)}
        T.text(x0, -0.24, name, fontsize=FS_SMALL, fontweight="bold", color=MUTED); T.text(x0, -0.1, sub, fontsize=7.2, color=MUTED)
        ax = pg.axes(x + x0, y, aw, 3 * unit)
        ax.set_xlim(*lim); ax.set_ylim(3, 0); ax.set_yticks([]); ax.set_xticks(ticks); ax.tick_params(axis="x", labelsize=7.2)
        for i, r in enumerate(("inc", "old", "new")):
            if m in RATIOS:
                ax.barh(i + 0.5, val[r], height=0.7, color=FILL[r], zorder=2)
            else:
                ax.plot([lim[0], val[r]], [i + 0.5] * 2, color=FILL[r], lw=1.4, alpha=0.5, zorder=2)
                ax.scatter(val[r], i + 0.5, s=34, color=FILL[r], linewidth=0, zorder=3)
            T.text(x0 + aw + 0.07, (i + 0.5) * unit, f"{val[r]:.{d}f}", color=TONE[r], fontweight="bold" if r == "new" else "normal", **SIDE)
        gain = val["new"] - val["old"]
        T.text(x0 + aw + (0.82 if d == 2 else 0.98), 2.5 * unit, signed(gain, 2 if d == 2 else 3), ha="right", va="center_baseline", fontsize=7.2, color=NEW if gain > 0 else BAD, fontweight="bold")
    diff = [R.v("new", k, "epr") - R.v("old", k, "epr") for k in R.ids]
    lo, hi = boot_mean_ci(diff)
    rise = sum(R.moved(k, "epr") > 0 for k in R.ids)
    assert all(R.mean("new", m) > R.mean("old", m) > top[m] for m in ("epr", "auprc_ratio", "auroc")) and top["dir_acc"] < R.mean("new", "dir_acc") < R.mean("old", "dir_acc")
    pg.title(x, y - 0.88, "A", f"On average, {R.name['new']} ranks links better than {R.name['old']} and the best incumbent; direction slips slightly",
             f"Mean of {len(R.ids)} benchmarks. The incumbent is the best of {R.n_inc} methods, chosen again for each dataset and score. Signed numbers: change since {R.name['old']}.",
             f"Early precision rises on {rise} of {len(R.ids)}, by {signed(np.mean(diff), 2)} on average (95% CI over datasets {signed(lo, 2)} to {signed(hi, 2)}).")
    return y + 3 * unit + 0.2


def fig1_datasets(pg, R, x, y, unit=0.212):
    """B: every dataset against the incumbents on that dataset, by two measures."""
    slots, bands, pos = [], [], 0.0
    for name, keys in GROUPS:
        bands.append((name, pos, pos + 1 + len(keys)))
        slots += [(k, pos + 1.45 + i) for i, k in enumerate(keys)]
        pos += 1 + len(keys) + 0.3
    total = pos - 0.3
    W, H, lab = pg.w - 2 * x, total * unit, 1.46
    back = pg.canvas(x, y, W, H); back.set_ylim(total, 0); back.set_zorder(-1)
    for name, a, b in bands:
        back.add_patch(Rectangle((0, a), W, b - a, fc=BAND, ec="none"))
        back.text(0.07, a + 0.55, name, fontsize=FS_SMALL, fontweight="bold", color=MUTED, va="center")
    for k, yy in slots:
        back.text(lab, yy, ROW[k], ha="right", va="center", fontsize=FS)
    tone = {"win": NEW, "tie": MUTED, "loss": BAD}
    blocks = [("epr", lab + 0.16, 1.62, (1.05, 58), [2, 5, 10, 20, 50], "Early precision ratio"),
              ("auprc_ratio", lab + 3.9, 1.36, (0.95, 33), [1, 2, 5, 10, 20], "AUPRC ratio")]
    for metric, x0, w, lim, ticks, label in blocks:
        ax = pg.axes(x + x0, y, w, H)
        ax.set_xscale("log"); ax.set_xlim(*lim); ax.set_ylim(total, 0); bare_y(ax)
        name_x, gain_x, move_x = x0 + w + 0.09, x0 + w + 1.44, x0 + w + 1.92
        if metric == "auprc_ratio":
            move_x = W - 0.06; gain_x = move_x - 0.46
        for k, yy in slots:
            (who, best), new, out = R.best(k, metric), R.v("new", k, metric), R.outcome(k, metric)
            rest = [s for m, s in R.rivals(k, metric).items() if m not in who]
            assert lim[0] < min(rest) and max(rest) <= best and new < lim[1]
            m_rest(ax, rest, [yy] * len(rest))
            ax.plot([best, new], [yy, yy], color=tone[out], lw=2.4, alpha=0.32, solid_capstyle="butt", zorder=2)
            m_inc(ax, best, yy); m_old(ax, R.v("old", k, metric), yy); m_new(ax, new, yy)
            back.text(name_x, yy, ", ".join(METHOD.get(m, m) for m in who), color=INC_TXT, va="center", fontsize=FS_SMALL)
            back.text(gain_x, yy, signed(new - best), color=tone[out], ha="right", va="center", fontsize=FS_SMALL,
                      fontweight="normal" if out == "tie" else "bold")
            move = new - R.v("old", k, metric)
            back.text(move_x, yy, signed(move), color=OLD_TXT if move > 0 else BAD, ha="right", va="center", fontsize=FS_SMALL)
        for yy, a, b, c in ((-0.95, "", "Gain", "Since"), (-0.33, "Best incumbent", "over it", R.name["old"])):
            back.text(name_x, yy, a, fontsize=FS_SMALL, color=MUTED, va="center"); back.text(gain_x, yy, b, fontsize=FS_SMALL, color=MUTED, ha="right", va="center")
            back.text(move_x, yy, c, fontsize=FS_SMALL, color=OLD_TXT, ha="right", va="center")
        log_ticks(ax.xaxis, ticks); ax.set_xlabel(f"{label}, fold over random (log scale)", labelpad=3)
    n = len(R.ids)
    (w, t, l), before = R.tally("epr"), R.tally("auprc_ratio", "old")
    aw, at, al = R.tally("auprc_ratio")
    assert l == 0 and w + t == n and R.tally("epr", "old") == (w, t, l)
    ties = [k for k in R.ids if R.outcome(k, "epr") == "tie"]
    assert all(R.v("new", k, "epr") < R.best(k, "epr")[1] < R.v("old", k, "epr") for k in ties)  # just below now, just above before
    gain = [R.v("new", k, "epr") - R.best(k, "epr")[1] for k in R.ids]
    lo, hi = boot_mean_ci(gain)
    pg.title(x, y - 0.88, "B", f"Early precision beats the best incumbent on {w} of {n} benchmarks and ties on the other {t}",
             f"Mean gain {signed(np.mean(gain), 2)} (95% CI {lo:.1f} to {hi:.1f}). A tie is within {100 * TIE:.0f}%: both ties are now just below the incumbent; in {R.name['old']} they were just above it.",
             f"On AUPRC, {some(aw, 'win', 'wins')}, {some(at, 'tie', 'ties') if at else 'no ties'} and {some(al, 'loss', 'losses')}; {R.name['old']} had {some(before[0], 'win', 'wins')}, {some(before[1], 'tie', 'ties')} and {some(before[2], 'loss', 'losses')}.")
    return y + H


def fig1_cells(pg, R, x, y, w):
    """C: the five single-cell datasets, ranking links over all pairs, within each regulator and within each target."""
    lab, unit, step = 0.76, 0.138, 0.66
    cw = (w - lab) / len(CELLS)
    kinds = [("epr", "All links", "ranked together"), ("wR_epr", "Per", "regulator"), ("wT_epr", "Per", "target")]
    digits = lambda v: fixed(v, 1 if v >= 100 else 2)
    T = pg.canvas(x, y, w, len(kinds) * step)
    for j, k in enumerate(CELLS):
        a, b = R.short(k).split(", ")
        T.text(lab + j * cw, -0.2, a, fontsize=FS_SMALL, fontweight="bold", color=MUTED); T.text(lab + j * cw, -0.07, b, fontsize=7.2, color=MUTED)
    for i, (m, a, b) in enumerate(kinds):
        y0 = i * step + 0.16
        mid = y0 + 1.5 * unit
        for q, line in enumerate(("All links", "together") if m == "epr" else (a, b)):
            T.text(lab - 0.12, mid - 0.02 + 0.13 * q, line, ha="right", va="baseline", fontsize=FS_SMALL)
        for j, k in enumerate(CELLS):
            val = {"inc": R.best(k, m)[1], "old": R.v("old", k, m), "new": R.v("new", k, m)}
            ax = bars(pg, x + lab + j * cw, y + y0, cw - 0.45, [(r, v, digits(v)) for r, v in val.items()], unit, max(val.values()), line=1)
            ax.axvline(1, color=BAD, lw=0.9, ls=(0, (2, 1.5)), zorder=4)
            rel = 100 * (val["new"] / val["old"] - 1)
            T.text(lab + j * cw, y0 - 0.035, f"{signed(rel, 0)}%", fontsize=FS_SMALL, fontweight="bold", color=NEW if rel >= 0.5 else BAD if rel <= -0.5 else MUTED)
    rel = {k: R.v("new", k, "epr") / R.v("old", k, "epr") for k in CELLS}
    fall = [k for k in CELLS if R.v("new", k, "wT_epr") / R.v("old", k, "wT_epr") < 0.995]
    level = [k for k in CELLS if abs(R.v("new", k, "wT_epr") / R.v("old", k, "wT_epr") - 1) < 0.005]
    under = [k for k in CELLS if R.v("new", k, "wT_epr") < 1]
    assert min(rel.values()) > 1 and max(rel, key=rel.get) == BMMC and len(fall) == 3 and level == [CELLS[0]] and under == [REPLOGLE]
    fold = R.v("new", BMMC, "wR_epr") / R.v("old", BMMC, "wR_epr")
    pg.title(x, y - 0.98, "C", "All five single-cell sets gain overall; three lose per target",
             "Early precision, fold over random (dashed: random, 1). Percent: change since",
             f"{R.name['old']}. Each group of bars has its own scale, from zero. Per regulator, bone",
             f"marrow rises {fold:.1f}-fold. Per target, Replogle falls to below random.")
    return y + len(kinds) * step


def fig1_calls(pg, R, x, y, w, unit=0.19):
    """D: links called at a 5% false discovery rate, split by whether the reference holds them."""
    lab, aw = 1.46, w - 1.46 - 0.92
    calls = {}
    for r in ("old", "new"):
        for k in R.ids:
            n, miss = int(R.run[r][k]["fdr_calls"]), R.run[r][k]["fdr_calls"] * R.run[r][k]["fdr_fdp"]
            assert abs(miss - round(miss)) < 1e-3 * max(n, 1)
            calls[r, k] = n, round(miss)
    shown = [k for k in R.ids if calls["new", k][0]]
    H = len(shown) * unit
    T, ax = pg.canvas(x, y, w, H), pg.axes(x + lab, y, aw, H)
    ax.set_xlim(0, 27); ax.set_ylim(len(shown), 0); ax.set_yticks([]); ax.set_xticks([0, 5, 10, 15, 20, 25]); ax.set_xlabel("Links called", labelpad=2)
    for i, k in enumerate(shown):
        n, miss = calls["new", k]
        ax.barh(i + 0.5, n - miss, height=0.7, color=NEW, zorder=2); ax.barh(i + 0.5, miss, left=n - miss, height=0.7, color="#E5A79E", zorder=2)
        T.text(lab - 0.08, (i + 0.5) * unit, R.short(k), ha="right", va="center_baseline", fontsize=FS)
        T.text(w, (i + 0.5) * unit, f"{n - miss} of {n}", ha="right", color=NEW, fontweight="bold", **SIDE)
    T.text(w, -0.05, "In reference", ha="right", va="baseline", fontsize=FS_SMALL, color=MUTED)
    most = sum(calls["new", k][1] > calls["new", k][0] / 2 for k in shown)
    differ = [k for k in R.ids if calls["new", k] != calls["old", k]]
    assert differ == [BMMC]
    pg.title(x, y - 0.8, "D", "Few links pass error control; most are not in a reference",
             "Calls at a 5% false discovery rate that a reference can judge: blue, in it; pink,",
             f"not in it (most on {most} of {len(shown)} sets; references are incomplete). None on the other",
             f"{len(R.ids) - len(shown)} sets. As in {R.name['old']}, except bone marrow ({calls['old', BMMC][0]} calls before).")
    return y + H + 0.32


def fig1_direction(pg, R, x, y, w, unit=0.2):
    """E: share of regulator-to-regulator links pointed the right way, on every dataset."""
    lab, x0 = 1.38, 1.9
    pw = w - x0 - 0.98
    ys, pos = {}, 0.55
    for _, keys in GROUPS:
        for k in keys:
            ys[k] = pos * unit; pos += 1
        pos += 0.4
    end = pos * unit
    rows = [(R.short(k), [k], ys[k]) for k in R.ids]
    rows += [(f"Mean, {len(R.real)} real", R.real, end), (f"{len(SIMULATED)} simulated", SIMULATED, end + unit), (f"all {len(R.ids)}", R.ids, end + 2 * unit)]
    H = end + 2.6 * unit
    T, ax = pg.canvas(x, y, w, H), pg.axes(x + x0, y, pw, H)
    ax.set_xlim(0.33, 1.0); ax.set_ylim(H, 0); bare_y(ax)
    ax.axvspan(0.33, 0.5, color=ZONE, lw=0, zorder=0); ax.axvline(0.5, color=BAD, lw=0.9, zorder=1)
    clear = {"old": set(), "new": set()}
    for name, keys, yy in rows:
        a, b = (R.mean(r, "dir_acc", keys) for r in ("old", "new"))
        up = R.moved(keys[0], "dir_acc") if len(keys) == 1 else b - a
        T.text(lab, yy, name, ha="right", va="center_baseline", fontsize=FS)
        T.text(x0 - 0.06, yy, nice(sum(R.pairs[k] for k in keys)), ha="right", color=MUTED, **SIDE)
        if len(keys) == 1:
            k, n = keys[0], R.pairs[keys[0]]
            for r, v in (("old", a), ("new", b)):
                lo, hi = wilson(v * n, n)
                if lo > 0.5:
                    clear[r].add(k)
            ax.plot([lo, hi], [yy, yy], color=NEW, lw=1.0, zorder=3.5, solid_capstyle="butt")
        m_old(ax, a, yy); m_new(ax, b, yy)
        T.text(w - 0.49, yy, "\u2192", ha="center", color=MUTED, **SIDE)
        T.text(w - 0.57, yy, f"{a:.3f}", ha="right", color=OLD_TXT, **SIDE)
        T.text(w, yy, f"{b:.3f}", ha="right", color=BAD if up < 0 else NEW if up > 0 else INK, fontweight="bold", **SIDE)
    T.text(x0 - 0.06, -0.05, "Links", ha="right", va="baseline", fontsize=FS_SMALL, color=MUTED)
    T.text(w - 0.57, -0.05, R.name["old"], ha="right", va="baseline", fontsize=FS_SMALL, color=OLD_TXT); T.text(w, -0.05, R.name["new"], ha="right", va="baseline", fontsize=FS_SMALL, color=NEW)
    T.plot([0.3, w], [end - 0.62 * unit] * 2, color=RULE, lw=0.8)
    ax.set_xticks([0.4, 0.6, 0.8, 1.0]); ax.set_xlabel("Share of links between regulators\npointed the right way", labelpad=3)
    n, up, down = len(R.ids), *(sum(s * R.moved(k, "dir_acc") > 0 for k in R.ids) for s in (1, -1))
    assert min(R.v("new", k, "dir_acc") for k in R.ids) > 0.5 and clear["old"] - clear["new"] == {BMMC} and clear["new"] < clear["old"]
    pg.title(x, y - 0.98, "E", f"Direction is above chance on all {n}",
             f"Mean {R.mean('old', 'dir_acc'):.4f} before, {R.mean('new', 'dir_acc'):.4f} now: up on {up} sets,",
             f"down on {down} (red), level on {n - up - down}. The 95% CI (thin line)",
             f"clears chance, 0.5, on {len(clear['new'])} of {n}; {R.name['old']} did on {len(clear['old'])}. On bone",
             "marrow it now touches chance.")
    return y + H + 0.55


def fig1_scores(pg, R, x, y, w, unit=0.212):
    """F: all eight scores on every dataset, against the best incumbent on that score and against the previous release."""
    lab, gap, head, sep = 1.42, 0.14, 0.72, 0.08
    cw = (w - lab - gap) / 8
    cols = [(m, h, lab + i * cw, True) for i, (m, h) in enumerate(FOLD)] + [(m, h, lab + gap + (4 + i) * cw, False) for i, (m, h) in enumerate(FRAC)]
    H = head + len(R.ids) * unit + 2 * sep + 0.36 + 3 * unit
    ax = pg.canvas(x, y, w, H)
    for x0, text, sub in ((lab, "Fold over random", "Early precision"), (lab + gap + 4 * cw, "Share, 0 to 1", "AUROC")):
        for a, b, yy, label, kw in ((0, 4, 0.05, text, dict(fontweight="bold", color=MUTED)), (1, 4, 0.3, sub, dict(color=INK))):
            ax.text(x0 + (a + b) / 2 * cw, yy, label, ha="center", va="baseline", fontsize=FS_SMALL, **kw)
            ax.plot([x0 + a * cw + 0.05, x0 + b * cw - 0.05], [yy + 0.06] * 2, color=RULE, lw=0.8)
    for m, lines, x0, _ in cols:
        ax.text(x0 + cw / 2, head - 0.1, " ".join(lines), ha="center", va="baseline", fontsize=7.4, color=INK)
    look = {"win": (CLEAR, NEW), "tie": ("#F1F2F5", MUTED), "loss": (PINK, PINK_TXT)}
    show = lambda v, rel: fixed(v, 1 if v >= 100 else 2) if rel else fixed(v, 3)
    yy, out, move = head, {}, {}
    for _, keys in GROUPS:
        for k in keys:
            mid = yy + unit / 2
            ax.text(lab - 0.08, mid, R.short(k), ha="right", va="center_baseline", fontsize=FS)
            for m, _, x0, rel in cols:
                v, d = R.v("new", k, m), R.moved(k, m)
                out[k, m], move[k, m] = R.outcome(k, m), d
                fill, color = look[out[k, m]]
                ax.add_patch(Rectangle((x0 + 0.01, yy + 0.01), cw - 0.02, unit - 0.02, fc=fill, ec="none"))
                ax.text(x0 + 0.44, mid, show(v, rel), ha="right", va="center_baseline", fontsize=7.6, color=color, fontweight="bold", zorder=5)
                ax.text(x0 + cw - 0.06, mid, shift(d, (1 if abs(d) >= 9.95 else 2) if rel else 3), ha="right", va="center_baseline", fontsize=7.0, color=BAD if d < 0 else OLD_TXT if d > 0 else MUTED, zorder=5)
            yy += unit
        yy += sep
    yy += 0.2
    ax.text(0, yy - 0.05, f"Mean of {len(R.ids)}", ha="left", va="baseline", fontsize=FS_SMALL, fontweight="bold", color=MUTED)
    ax.plot([0, w], [yy] * 2, color=RULE, lw=0.8)
    for r in ("inc", "old", "new"):
        bold = "bold" if r == "new" else "normal"
        ax.text(lab - 0.08, yy + unit / 2 + 0.02, "Best incumbent" if r == "inc" else R.full[r], ha="right", va="center_baseline", fontsize=FS, color=TONE[r], fontweight=bold)
        for m, _, x0, rel in cols:
            v = np.mean([R.best(k, m)[1] for k in R.ids]) if r == "inc" else R.mean(r, m)
            ax.text(x0 + 0.44 + (0 if rel else 0.03), yy + unit / 2 + 0.02, f"{v:.{2 if rel else 4}f}", ha="right", va="center_baseline", fontsize=7.6, color=TONE[r], fontweight=bold)
            if r == "new":
                d = v - R.mean("old", m)
                ax.text(x0 + cw - (0.06 if rel else 0.02), yy + unit / 2 + 0.02, signed(d, 2 if rel else 3), ha="right", va="center_baseline", fontsize=7.0, color=BAD if d < 0 else OLD_TXT)
        yy += unit
    win, tie, loss = R.tally(SCORES)
    was = R.tally(SCORES, "old")
    up, down = (sum(s * d > 0 for d in move.values()) for s in (1, -1))
    down_t = sum(move[k, "wT_epr"] < 0 for k in R.ids)
    assert win + tie + loss == len(out) == 104 and down_t == max(sum(move[k, m] < 0 for k in R.ids) for m in SCORES)
    lacking = [(k, m) for k in R.ids for m, r in R.inc[k]["methods"].items() if r["status"] == "ok" and "wT_epr" not in r]
    assert len(lacking) == 2 and lacking[0][1] == lacking[1][1]
    pg.title(x, y - 0.68, "F", f"Of {len(out)} scores, {win} lead the best incumbent, {tie} tie and {loss} trail; in {R.name['old']} it was {was[0]}, {was[1]} and {was[2]}",
             f"Bold: the {R.name['new']} score, on blue where it leads the best incumbent on that score, gray where it ties (within {100 * TIE:.0f}% or 0.01), pink where it trails.",
             f"Beside it, the change since {R.name['old']}: {up} scores rise and {down} fall (red), most often early precision per target ({down_t} of {len(R.ids)}). {lacking[0][1]} has no per-target",
             f"or per-regulator scores on {R.short(lacking[0][0])} and {R.short(lacking[1][0]).split(',')[0]}.")
    return y + H


def make_fig1(R):
    pg = Page(9.0, 19.96)
    x, W = 0.14, 9.0 - 0.28
    pg.text(x, 0.3, f"NOMOS ranks true regulatory links higher, on average, than the best of {R.n_inc} incumbents", fontsize=13, fontweight="bold")
    pg.key(x + 0.01, 0.57, [(m_new, R.full["new"], NEW), (m_old, R.full["old"], OLD_TXT),
                            (m_inc, "best incumbent per dataset", INC_TXT), (m_rest, f"other incumbents ({R.n_inc} in all; some timed out)", MUTED)], gap=0.2)
    slow = sorted((m for m, n in R.timeouts.items() if n), key=lambda m: -R.timeouts[m])
    one, every = ([R.v("new", k, m) for k in CRISPR] for m in ("wT_auroc", "auroc"))
    assert len(slow) == 3 and max(one) < 0.6 and min(every) > 0.85
    for i, line in enumerate((f"Run on CPUs, {listed(slow)} have no score on {listed(R.timeouts[m] for m in slow)} of the {len(R.ids)} datasets, where they reached a {TIME_LIMIT} s time limit.",
                              f"On the {len(CRISPR)} CRISPR screens ({', '.join(R.short(k).split(',')[0] for k in CRISPR)}), overall scores largely reflect each target gene's expression level and variance: within one target,",
                              f"ranking regulators is near chance, AUROC {min(one):.2f} to {max(one):.2f}, against {min(every):.2f} to {max(every):.2f} over all links (panel F).")):
        pg.text(x, 0.84 + 0.155 * i, line, fontsize=FS_SMALL, color=MUTED)
    a = fig1_means(pg, R, x, 2.4, W)
    b = fig1_datasets(pg, R, x, a + 1.32)
    wl, y2 = 4.62, b + 1.62
    c = fig1_cells(pg, R, x, y2, wl)
    d = fig1_calls(pg, R, x, c + 1.1, wl)
    xr = x + wl + 0.34
    e = fig1_direction(pg, R, xr, y2, x + W - xr)
    f = fig1_scores(pg, R, x, max(d, e) + 1.02, W)
    assert f < pg.h - 0.28, (a, b, c, d, e, f, pg.h)
    measured_on(pg, R, x)
    return pg.fig


# ---------------------------------------------------------------- figure 2

def fig2_costs(pg, x, y, w, groups, lab, unit=0.185, base=""):
    """Percent change since the previous release, as bars from zero, with both values; groups are (heading, [(label, before, now, format)])."""
    h = (sum(1 + len(rows) for _, rows in groups) + 0.25 * (len(groups) - 1)) * unit
    pw = w - lab - 0.06 - 1.62
    T, ax = pg.canvas(x, y, w, h), pg.axes(x + lab + 0.06, y, pw, h)
    ax.set_xlim(-6, 95); ax.set_ylim(h / unit, 0); bare_y(ax)
    pos, mid = 0.0, w - 0.98
    for head, rows in groups:
        T.text(0, (pos + 0.5) * unit, head, va="center_baseline", fontsize=FS_SMALL, fontweight="bold", color=MUTED); pos += 1
        ax.plot([0, 0], [pos, pos + len(rows)], color="#3A3A3A", lw=0.8, zorder=4)
        for label, a, b, fmt in rows:
            v, yy = 100 * (b / a - 1), (pos + 0.5) * unit
            assert -6 < v < 95
            color = BAD if v >= 1.5 else NEW
            ax.barh(pos + 0.5, v, height=0.66, color=color, alpha=0.85, zorder=2)
            T.text(lab, yy, label, ha="right", va="center_baseline", fontsize=FS_SMALL)
            T.text(mid, yy, "\u2192", ha="center", color=MUTED, **SIDE)
            T.text(mid - 0.09, yy, fmt(a), ha="right", color=OLD_TXT, **SIDE)
            T.text(mid + 0.09, yy, fmt(b), ha="left", color=NEW, fontweight="bold", **SIDE)
            T.text(w, yy, f"{signed(v, 0)}%", ha="right", color=color, fontweight="bold", **SIDE)
            pos += 1
        pos += 0.25
    ax.set_xticks([0, 40, 80]); ax.set_xticklabels(["0", "+40%", "+80%"])
    ax.set_xlabel(f"Change since {base}", labelpad=2)
    return y + h + 0.36


def fig2_cpu(pg, R, x, y, w):
    """A: fit time and peak memory of the same CPU fits in both releases."""
    d = R.d["paired_16vcpu_spot_cpu"]
    names = {"dream4_net1": "DREAM4 network 1", "dream5_net1": "DREAM5 network 1", "papalexi": "Papalexi, THP-1",
             "synth_10k_2000": "10,000 \u00d7 2,000", "synth_150k_2000": "150,000 \u00d7 2,000"}
    assert set(d) == set(names)
    pair = lambda k, f: (d[k][R.tag["old"]][f], d[k][R.tag["new"]][f])
    end = fig2_costs(pg, x, y, w, [(head, [(names[k], *pair(k, f), fmt) for k in names]) for head, f, fmt in
                                   (("Fit time (s)", "fit_s", seconds), ("Peak memory (MiB)", "vmhwm_mib", mib))], 1.26, base=R.name["old"])
    assert all(len(set(pair(k, "calls"))) == 1 for k in d) and not any(pair(k, "calls")[1] for k in names if "synth" in k)
    slow, mem = (max(100 * (b / a - 1) for a, b in (pair(k, f) for k in names)) for f in ("fit_s", "vmhwm_mib"))
    pg.title(x, y - 0.8, "A", f"On a CPU, fits take up to {slow:.0f}% longer",
             f"Memory rises by at most {mem:.0f}%. The same 16-vCPU machine, one run each,",
             "with error control; both versions call the same number of links. Sizes",
             "are cells \u00d7 genes, on data with no links.")
    return end


def fig2_gpu(pg, R, x, y, w):
    """B: time and memory of the two largest GPU fits, and time of all benchmarks, in both releases."""
    d = dict(R.d["paired_l4_scaling_nvml"])
    earlier = [float(v) for v in re.search(r"earlier paired 1M run: v2\.9\.0 ([\d.]+) s vs v2\.11\.0 ([\d.]+) s", d.pop("workload_note")).groups()]
    sets = {"wide_5k_36601": "5,000 cells \u00d7 36,601 genes", "tall_1m_2000": "1,000,000 cells \u00d7 2,000 genes"}
    kinds = [("fit_s", "Fit time (s)", seconds), ("host_peak_mib", "Host memory (MiB)", mib), ("vram_peak_mib", "GPU memory (MiB)", mib), ("dev_peak_mib", "\u2026 held by NOMOS", lambda v: f"{v:,.1f}")]
    assert set(d) == set(sets) and not any(r["calls"] for v in d.values() for r in v.values())
    pair = lambda k, f: (d[k][R.tag["old"]][f], d[k][R.tag["new"]][f])
    total = tuple(R.d["open13_summary"]["paired_l4_sequential_wall_s"][R.tag[r]] for r in ("old", "new"))
    groups = [(name, [(label, *pair(k, f), fmt) for f, label, fmt in kinds]) for k, name in sets.items()]
    end = fig2_costs(pg, x, y, w, groups + [(f"All {len(R.ids)} open benchmarks", [("Fit time (s)", *total, seconds)])], 1.26, base=R.name["old"])
    share = [100 * (b / a - 1) for a, b in [pair(k, "fit_s") for k in sets] + [total]]
    more, flat = (pair(k, "host_peak_mib")[1] - pair(k, "host_peak_mib")[0] for k in sets)
    slower = pair("tall_1m_2000", "fit_s")
    assert more > 2 * GiB and abs(flat) < 1
    pg.title(x, y - 0.8, "B", f"On a GPU, fits take {min(share):.0f}% to {max(share):.0f}% longer",
             f"Wide data need {more / GiB:.1f} GiB more host memory. The same NVIDIA L4,",
             f"one run each: a million cells took {slower[1] - slower[0]:.1f} s longer; in an earlier",
             f"pair of runs, on a pre-release build, {earlier[1] - earlier[0]:.1f} s. No false calls.")
    return end


def out_of(text):
    """The two counts of a result such as "0/5980 (...)"."""
    a, b = text.split("/", 1)
    return int(a.split("=")[-1]), int(b.split(" ")[0].split("(")[0])


def fig2_nulls(pg, R, x, y, w, unit=0.185):
    """C: false calls in every null check, beside the number of links each check could have called."""
    core, atlas = R.d["null_calibration"]["foundry_core_17"], R.d["null_calibration"]["active_multilineage_10k_6"]
    fmts = ("raw", "norm_log1p", "binary_01")
    tests = [("Uneven sequencing depth", [("Depth rises 10-fold across cells", [f"c1_depth_ramp_10x_{f}" for f in fmts]),
                                          ("Half the cells at one-third depth", [f"c1_thinning_5050_3x_{f}" for f in fmts]),
                                          ("Every cell at equal depth", [f"c1_equal_depth_simplex_{f}" for f in fmts[:2]]),
                                          ("Real Norman depths, 3 draws", ["c1_norman_full11855_dp_raw"])]),
             ("Data with no links", [("4,000 to 20,000 cells", ["c5_ladder_nb_4000x2000", "c5_ladder_nb_10000x2500", "c5_ladder_nb_20000x2500"]),
                                     ("36,601 genes", ["c5_wide_36601_counts"]),
                                     ("4 to 10 cell types, 10,000 cells", sorted(atlas))]),
             ("Swapped or repeated", [("Sham perturbation, both orders", ["c4_role_swap_null"]),
                                      ("Papalexi subset, reordered", ["c2_row_shuffle_papalexi", "c2_col_shuffle_papalexi"]),
                                      ("Papalexi subset, 5 seeds", ["c3_5seed_papalexi"])])]
    seen, rows, pos = [], [], 0.0
    for head, group in tests:
        rows.append((pos + 0.5, head, None, None, None)); pos += 1
        for name, keys in group:
            false, size = 0, []
            for k in keys:
                v = atlas[k] if k in atlas else core[k]
                if k in atlas:
                    false += v["false_calls"]; size.append(v["links_tested"])
                elif k == "c3_5seed_papalexi":
                    calls = json.loads(v[len("calls="):v.index("]") + 1])
                    assert len(calls) == 5; false += sum(calls); size.append(R.d["null_calibration"]["papalexi_5seed_links_tested_per_seed"])
                else:
                    for t in v.values() if isinstance(v, dict) else [v]:
                        a, b = out_of(t)
                        false += a; size.append(b)
            seen += keys
            rows.append((pos + 0.5, name, len(keys), size, false)); pos += 1
        pos += 0.2
    assert sorted(seen) == sorted([*core, *atlas]) and R.d["null_calibration"]["all_zero_calls"] and not any(r[4] for r in rows)
    h, lab, pw = (pos - 0.2) * unit, 2.3, w - 2.3 - 1.14
    T, ax = pg.canvas(x, y, w, h), pg.axes(x + lab + 0.62, y, pw, h)
    ax.set_xscale("log"); ax.set_xlim(5, 8e6); ax.set_ylim(h / unit, 0); bare_y(ax)
    for p, name, n, size, false in rows:
        if n is None:
            T.text(0, p * unit, name, va="center_baseline", fontsize=FS_SMALL, fontweight="bold", color=MUTED); continue
        T.text(lab, p * unit, name, ha="right", va="center_baseline", fontsize=FS)
        T.text(lab + 0.36, p * unit, str(n), ha="right", color=MUTED, **SIDE)
        ax.plot([5, 8e6], [p, p], color=TRACK, lw=0.8, zorder=0.5)
        ax.plot([min(size), max(size)], [p, p], color=NEW, lw=1.4, zorder=2); ax.scatter(size, [p] * len(size), s=22, color=NEW, linewidth=0, zorder=3)
        T.add_patch(Rectangle((w - 0.42, (p - 0.44) * unit), 0.42, 0.88 * unit, fc=CLEAR, ec="none"))
        T.text(w - 0.21, p * unit, str(false), ha="center", color=NEW, fontweight="bold", **SIDE)
    for xx, text, ha in ((lab + 0.36, "Checks", "right"), (w, "False calls", "right")):
        T.text(xx, -0.05, text, ha=ha, va="baseline", fontsize=FS_SMALL, color=MUTED)
    log_ticks(ax.xaxis, [10, 1e3, 1e5], lambda v: {10: "10", 1e3: "1k", 1e5: "100k"}[v])
    ax.set_xlabel("Links tested in one check (log scale)", labelpad=2)
    n, cpu = len(core) + len(atlas), R.d["paired_16vcpu_spot_cpu"]["papalexi"]
    assert R.d["null_calibration"]["papalexi_5seed_links_tested_per_seed"] < cpu["n_tfs"] * (cpu["n_genes"] - 1)  # hence "subset"
    pg.title(x, y - 0.82, "C", f"No false calls in any of {n} null checks",
             "Calls at a 5% false discovery rate where no link exists, on raw counts,",
             "log-normalized or on/off data. The Papalexi rows are real data that give",
             "no calls; none appears when they are reordered or the seed changes.")
    return y + h + 0.32


def fig2_repeat(pg, R, x, y, w, unit=0.185):
    """D: largest change in any link weight when the same data are fitted elsewhere or in another form."""
    d, old = R.d["parity_and_invariants"], R.p
    parity, synth = d["cpu_cuda_parity_open4"], d["cpu_cuda_parity_synthetic_jitter_log1p_max_dw"]
    core = {"new": R.d["null_calibration"]["foundry_core_17"], "old": old["null_guards"]}
    moved = lambda r, k: float(core[r][k].split("max_dW=")[1])
    pad = [v for s in (d["zero_column_padding_cuda"], *d["zero_column_padding_cpu"].values()) for v in s.values()]
    assert not any(pad) and not any(v["flips"] for v in parity.values()) and all(core[r][k].startswith("flips=0/") for r in core for k in ("c2_row_shuffle_papalexi", "c2_col_shuffle_papalexi"))
    scale = d["scale_invariance_1e8_max_dw"]
    groups = [("On a CPU against a GPU", [("Bone marrow subset" if k == BMMC else R.short(k), None, parity[k]["max_dW"]) for k in R.ids if k in parity]
               + [("Simulated log data", None, synth)]),
              ("Same data, other form", [("Cells reordered", moved("old", "c2_row_shuffle_papalexi"), moved("new", "c2_row_shuffle_papalexi")),
                                         ("Genes reordered", moved("old", "c2_col_shuffle_papalexi"), moved("new", "c2_col_shuffle_papalexi")),
                                         ("Rescaled 10$^{8}$-fold", scale["v290"], scale["v2110"]), ("Empty genes added", 0.0, 0.0)])]
    h, lab = (sum(1 + len(r) for _, r in groups) + 0.2) * unit, 1.4
    pw, zero = w - lab - 0.1, 3e-16
    T, ax = pg.canvas(x, y, w, h), pg.axes(x + lab + 0.06, y, pw, h)
    ax.set_xscale("log"); ax.set_xlim(1.2e-16, 1e-6); ax.set_ylim(h / unit, 0); bare_y(ax)
    single = float(np.finfo(np.float32).eps)
    ax.axvline(single, color=MUTED, lw=0.9, ls=(0, (3, 2)), zorder=1)
    ax.text(single * 0.6, 0.55, "single-precision step", ha="right", va="center_baseline", fontsize=7.2, color=MUTED)
    pos = 0.0
    for head, rows in groups:
        T.text(0, (pos + 0.5) * unit, head, va="center_baseline", fontsize=FS_SMALL, fontweight="bold", color=MUTED); pos += 1
        for name, a, b in rows:
            T.text(lab, (pos + 0.5) * unit, name, ha="right", va="center_baseline", fontsize=FS)
            ax.plot([1.2e-16, 1e-6], [pos + 0.5] * 2, color=TRACK, lw=0.8, zorder=0.5)
            if a is not None:
                m_old(ax, a or zero, pos + 0.5, s=46)
            if b == synth:  # measured on a pre-release build
                ax.scatter(b, pos + 0.5, s=24, marker="D", facecolor="white", edgecolor=NEW, linewidth=1.1, zorder=6)
            else:
                m_new(ax, b or zero, pos + 0.5)
            pos += 1
        pos += 0.2
    ax.xaxis.set_major_locator(FixedLocator([zero, 1e-13, 1e-10, 1e-7])); ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(["0", *(f"10$^{{\\minus {n}}}$" for n in (13, 10, 7))])
    ax.set_xlabel("Largest change in any weight (log scale)", labelpad=2)
    top = max(v["max_dW"] for v in parity.values())
    assert 2e-11 < top < 3e-11 and max(b for _, rows in groups for n, _, b in rows if n != "Simulated log data") == top
    pg.title(x, y - 0.82, "D", "Weights barely depend on hardware, order or scale",
             f"On {len(parity)} benchmarks a CPU and a GPU agree to within {power(top)}",
             "and make the same calls. Simulated log data with a tiny added",
             f"offset moved most, by {power(synth)} (diamond: a pre-release build).")
    return y + h + 0.34


def fig2_planted(pg, R, x, y, w, unit=0.185):
    """E: planted links whose sign, direction or presence each release gets right."""
    d = R.d["parity_and_invariants"]
    sign, way, floor, silent = d["confounded_repressor_wrong_signs"], d["rare_on_repressor_dir_acc"], d["perturbation_noise_floor_auroc"], d["perturbation_silent_control_recall"]
    fmts = [("gaussian", "Gaussian data"), ("raw_counts", "raw counts"), ("log1p", "log counts")]
    count = lambda text: tuple(int(v) for v in text.split("/"))
    right = lambda s: (s["total"] - s["wrong"], s["total"])
    groups = [("Repressor masked by a hidden factor: sign", [(name, right(sign["v290"][f]), right(sign["v2110"][f])) for f, name in fmts]
               + [("4 million links", None, right(sign["v2110_4m_dense"]))]),
              ("Activating feed-forward loop: sign", [("regulator pair", None, count(d["coherent_ffl_positive"]))]),
              ("Repressor on in few cells: direction", [(name, *((way[r][f]["correct"], way[r][f]["total"]) for r in ("v290", "v2110"))) for f, name in fmts]),
              ("Genes silent in control cells: links called", [(name, count(silent["v290"][k]), count(silent["v2110"][k])) for k, name in
                                                               (("silent_tf_to_10_targets", "silent regulator"), ("active_tf_to_5_silent_targets", "silent targets"), ("active_tf_to_5_expressed_targets", "expressed targets"))]),
              ("Real above sham perturbations: AUROC", [(name, floor["v290"][f], floor["v2110"][f]) for f, name in fmts])]
    share = lambda v: v[0] / v[1] if isinstance(v, tuple) else v
    h, lab = (sum(1 + len(r) for _, r in groups) + 0.2 * (len(groups) - 1)) * unit, 1.2
    pw = w - lab - 0.1 - 1.3
    T, ax = pg.canvas(x, y, w, h), pg.axes(x + lab + 0.1, y, pw, h)
    ax.set_xlim(0, 1); ax.set_ylim(h / unit, 0); bare_y(ax)
    pos, failed, fixed_now, short = 0.0, 0, 0, []
    for head, rows in groups:
        T.text(0, (pos + 0.5) * unit, head, va="center_baseline", fontsize=FS_SMALL, fontweight="bold", color=MUTED); pos += 1
        for name, a, b in rows:
            yy, count_ = pos + 0.5, isinstance(b, tuple)
            T.text(lab, yy * unit, name, ha="right", va="center_baseline", fontsize=FS)
            ax.plot([0, 1], [yy, yy], color=TRACK, lw=0.8, zorder=0.5)
            if a is not None:
                ax.plot([share(a), share(b)], [yy, yy], color=NEW, lw=2.4, alpha=0.3, solid_capstyle="butt", zorder=2); m_old(ax, share(a), yy, s=46)
                if share(a) < 0.7:
                    failed += 1; fixed_now += share(b) == 1
                    short += [(head, name, b)] if share(b) < 1 else []
                else:
                    assert share(a) == share(b) == 1
            if count_:
                ax.plot(wilson(*b), [yy, yy], color=NEW, lw=1.0, zorder=3)
            m_new(ax, share(b), yy)
            x_mid = w - 0.78
            if a is not None:
                T.text(x_mid, yy * unit, "\u2192", ha="center", color=MUTED, **SIDE)
                T.text(x_mid - 0.09, yy * unit, str(a[0]) if count_ else f"{a:.2f}", ha="right", color=OLD_TXT, **SIDE)
            T.text(x_mid + 0.09, yy * unit, f"{b[0]} of {b[1]}" if count_ else f"{b:.2f}", ha="left", color=NEW, fontweight="bold", **SIDE)
            pos += 1
        pos += 0.2
    ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "50%", "100%"]); ax.set_xlabel("Share right, or AUROC", labelpad=2)
    assert len(short) == 1 and fixed_now == failed - 1 and "direction" in short[0][0] and short[0][1] == "Gaussian data"
    pg.title(x, y - 0.76, "E", f"Of {failed} planted tests that {R.name['old']} fails, {fixed_now} now pass in full",
             "The other, the direction of a rarely active repressor in Gaussian data, reaches",
             f"{short[0][2][0]} of {short[0][2][1]}. Thin lines are 95% CIs. No {R.name['old']} value is recorded for the",
             "test with 4 million links or for the feed-forward loop.")
    return y + h + 0.34


def fig2_artifacts(pg, R, x, y, w, h=1.35):
    """F: the log scale read from the data against the true one, and the jump in weights when one gene is added."""
    d = R.d["parity_and_invariants"]
    log, raw, edge = d["exposure_link_log1p_scale_recovery"], d["exposure_link_bimodal_clink"], d["g1024_boundary_rel_l2"]
    pw = 1.45
    ax = pg.axes(x + 0.42, y, pw, h)
    true, est = ([v[f] for v in log.values()] for f in ("true_max", "est_c_link"))
    ax.plot([0, 12], [0, 12], color=RULE, lw=0.9, zorder=1)
    ax.set_xlim(-0.6, 12.6); ax.set_ylim(-0.6, 12.6); ax.set_xticks([0, 5, 10]); ax.set_yticks([0, 5, 10])
    m_old(ax, 0, raw["v290"], s=46); m_new(ax, [0] + true, [raw["v2110"]] + est)
    ax.annotate("raw counts", (0, 0.35), (9, 0), textcoords="offset points", va="center_baseline", fontsize=7.4, color=INK)
    size = {"1e3": "1,000", "1e4": "10,000", "1e5": "100,000", "1e6": "1 million"}
    for (k, v), name in zip(log.items(), (size[k] for k in log)):
        left = v["true_max"] > 6
        ax.annotate(name, (v["true_max"], v["est_c_link"]), (-6, 1) if left else (7, -1), textcoords="offset points", ha="right" if left else "left", va="center_baseline", fontsize=7.4, color=INK)
    ax.set_xlabel("True log curvature", labelpad=2); ax.set_ylabel("Fitted", labelpad=2)
    x2 = x + 0.42 + pw + 0.42
    w2 = w - (x2 - x)
    rows = [("old", "1 regulator", edge["v290_t1"]), ("new", "1 regulator", edge["v2110_t1"]), ("new", "3", edge["v2110_t3"]), ("new", "10", edge["v2110_t10"])]
    unit = 0.2
    T = pg.canvas(x2, y, w2, h)
    for i, line in enumerate(("Change in all weights when", "gene 1,025 is added, by", "number of regulators")):
        T.text(0, 0.08 + 0.14 * i, line, va="baseline", fontsize=FS_SMALL, color=INK)
    y0, l2 = 0.5, 0.68
    bx = pg.axes(x2 + l2, y + y0, w2 - l2 - 0.48, 4 * unit)
    bx.set_xlim(0, edge["v290_t1"]); bx.set_ylim(4, 0); bx.set_yticks([]); bx.set_xticks([]); bx.spines["bottom"].set_visible(False)
    for i, (r, name, v) in enumerate(rows):
        bx.barh(i + 0.5, v, height=0.72, color=FILL[r], zorder=2)
        bx.annotate(f"{fixed(100 * v, 2)}%", (v, i + 0.5), (3, 0), textcoords="offset points", va="center_baseline", fontsize=FS_SMALL, color=TONE[r], fontweight="bold" if r == "new" else "normal", annotation_clip=False)
        T.text(l2 - 0.06, y0 + (i + 0.5) * unit, name, ha="right", va="center_baseline", fontsize=FS_SMALL)
    assert raw["v2110"] == 0 and max(abs(a - b) for a, b in zip(true, est)) < 1e-5
    fold = edge["v290_t1"] / edge["v2110_t1"]
    pg.title(x, y - 0.76, "F", f"Two artifacts of {R.name['old']} are gone or {fold:.0f} times smaller",
             "Left: raw counts from two cell groups are no longer read as partly",
             f"logged ({raw['v290']:.2f}, now 0); log data at 1,000 to 1 million counts per cell",
             "are read exactly. Right: a smaller jump where solvers change.")
    return y + h + 0.36


def fig2_norman(pg, R, x, y, w, unit=0.2):
    """G: predicted against measured change of held-out double perturbations."""
    d = R.d["parity_and_invariants"]["norman_2019_paired"]
    lab, rows = 1.1, [("All genes", "all_r"), ("Top 20 genes", "top20_r")]
    h, pw = len(rows) * unit, w - lab - 1.2
    T, ax = pg.canvas(x, y, w, h), pg.axes(x + lab + 0.08, y, pw, h)
    ax.set_xlim(0, 1); ax.set_ylim(len(rows), 0); bare_y(ax); ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "0.5", "1"]); ax.set_xlabel("Correlation", labelpad=2)
    for i, (name, k) in enumerate(rows):
        a, b = d["v290"][k], d["v2110"][k]
        assert a == b
        ax.plot([0, 1], [i + 0.5] * 2, color=TRACK, lw=0.8, zorder=0.5); m_old(ax, a, i + 0.5, s=46); m_new(ax, b, i + 0.5)
        T.text(lab, (i + 0.5) * unit, name, ha="right", va="center_baseline", fontsize=FS)
        T.text(w - 0.55, (i + 0.5) * unit, "\u2192", ha="center", color=MUTED, **SIDE)
        T.text(w - 0.64, (i + 0.5) * unit, f"{a:.4f}", ha="right", color=OLD_TXT, **SIDE); T.text(w - 0.46, (i + 0.5) * unit, f"{b:.4f}", ha="left", color=NEW, fontweight="bold", **SIDE)
    add, n = d["v290_readme_additive_baseline"], re.search(r"([\d,]+) genes, (\d+) held-out doubles", d["note"]).groups()
    assert add["all_r"] > d["v2110"]["all_r"] and add["top20_r"] > d["v2110"]["top20_r"]
    pg.title(x, y - 0.82, "G", "Norman 2019: predictions are unchanged",
             f"Predicted against measured change in {n[1]} held-out doubles, {n[0]}",
             f"genes. In the {R.name['old']} evaluation, a different script, adding the",
             f"two single effects did better: {fixed(add['all_r'], 4)} and {fixed(add['top20_r'], 4)}.")
    return y + h + 0.34


def fig2_settings(pg, R, x, y, w, h=0.98, gap=0.24):
    """H: early precision and AUPRC when each of six internal terms is halved or doubled."""
    d = R.d["sensitivity_0.5x_2x_sweep"]
    cols = [("Components used to\nfind cell types", "r_sub_8_0.5x", "r_sub_32_2x"), ("Weight of shared\nco-expression", "m2_wco_0.25_0.5x", "m2_wco_1.00_2x"),
            ("Cap on scaling\nof targets", "m3_ctcap_0.5x", "m3_ctcap_2x"), ("Exponent on regulator\nreliability", "m3_etf_pow1_0.5x", "m3_etf_pow4_2x"),
            ("Exponent on effective\ndimension", "m3_fraw_pow1_0.5x", "m3_fraw_pow4_2x"), ("Exponent on links\nbetween regulators", "tf_env_pow1_0.5x", "tf_env_pow4_2x")]
    assert {k for c in cols for k in c[1:]} | {"base_1x"} == set(d)
    sets = [("fran", CELLS[0], "#0E7C6B", "o"), ("bmmc", BMMC, "#7B4FA3", "s"), ("papa", "papalexi2021_thp1_eccite", "#B4570C", "^")]
    kinds = [("epr", "epr", "Early precision", (-25, 6.5), [-20, -10, 0]), ("apr", "auprc_ratio", "AUPRC", (-25, 6.5), [-20, -10, 0])]
    for s, k, *_ in sets:
        for f, m, *_ in kinds:
            assert abs(d["base_1x"][s][f] - R.v("new", k, m)) < 1e-9, (s, f)  # the sweep starts from the released scores
    x0, cw = 0.56, (w - 0.56) / len(cols)
    worst = {}
    for i, (f, m, label, lim, ticks) in enumerate(kinds):
        for j, (name, lo, hi) in enumerate(cols):
            ax = pg.axes(x + x0 + j * cw, y + i * (h + gap), cw - 0.12, h)
            ax.set_xlim(-0.3, 3.35); ax.set_ylim(*lim); ax.axhline(0, color=RULE, lw=0.9, zorder=0.5); ax.axvspan(2.5, 3.35, color=BAND, lw=0, zorder=0)
            ax.set_yticks(ticks); ax.set_yticklabels([f"{signed(t, 0)}%" for t in ticks] if j == 0 else [])
            ax.set_xticks([0, 1, 2, 2.93]); ax.set_xticklabels(["\u00bd\u00d7", "1\u00d7", "2\u00d7", R.name["old"]] if i == len(kinds) - 1 else [])
            for shift_, (s, k, color, mark) in enumerate(sets):
                base = d["base_1x"][s][f]
                v = [100 * (d[q][s][f] / base - 1) for q in (lo, "base_1x", hi)]
                was = 100 * (R.v("old", k, m) / base - 1)
                worst[f] = max(worst.get(f, 0), *map(abs, v))
                assert min(v) > was and lim[0] < was and max(v) < lim[1], (name, s, f)
                ax.plot(np.arange(3) + 0.13 * (shift_ - 1), v, color=color, lw=1.5, marker=mark, ms=4.2, mec="white", mew=0.4, zorder=3, clip_on=False)
                ax.scatter(2.93, was, s=24, marker=mark, facecolor="white", edgecolor=color, linewidth=1.2, zorder=3)
            if i == 0:
                for line_no, line in enumerate(name.split("\n")):
                    pg.text(x + x0 + j * cw, y - 0.2 + 0.125 * line_no, line, fontsize=7.4, color=INK)
            if j == 0:
                ax.set_ylabel(label, labelpad=2)
    mark = lambda color, shape: lambda ax, a, b: ax.plot([a - 0.9, a, a + 0.9], [b] * 3, color=color, lw=1.5, marker=shape, ms=4.6, markevery=[1], mec="white", mew=0.4, clip_on=False)
    pg.key(x + x0, y - 0.47, [(mark(c, s), R.short(k), c) for _, k, c, s in sets], gap=0.24)
    pg.title(x, y - 1.02, "H", f"Halving or doubling any of {len(cols)} internal terms moves early precision by up to {worst['epr']:.1f}%, AUPRC by up to {worst['apr']:.1f}%",
             f"0.5\u00d7 and 2\u00d7 sensitivity, one term at a time against its default (1\u00d7), tested on these {len(sets)} single-cell sets only. Open marks show each set",
             f"on {R.name['old']}; its tested points all stay above that mark. Points are shifted sideways so that all show.")
    return y + len(kinds) * h + gap + 0.24


def make_fig2(R):
    pg = Page(9.0, 17.86)
    x, W = 0.14, 9.0 - 0.28
    pg.text(x, 0.3, f"NOMOS since {R.name['old']}: what the added accuracy costs, and what holds", fontsize=13, fontweight="bold")
    pg.key(x + 0.01, 0.57, [(m_new, R.full["new"], NEW), (m_old, R.full["old"], OLD_TXT)], gap=0.2)
    wl, wr = 4.34, 4.0
    xr = x + W - wr
    a = fig2_cpu(pg, R, x, 1.86, 4.12)
    b = fig2_gpu(pg, R, xr, 1.86, wr)
    y2 = max(a, b) + 1.2
    c = fig2_nulls(pg, R, x, y2, wl)
    d = fig2_repeat(pg, R, xr, y2, wr)
    y3 = max(c, d) + 1.2
    e = fig2_planted(pg, R, x, y3, wl)
    f = fig2_artifacts(pg, R, xr, y3, wr)
    g = fig2_norman(pg, R, xr, f + 1.16, wr)
    h = fig2_settings(pg, R, x, max(e, g) + 1.34, W)
    assert h < pg.h - 0.28, (a, b, c, d, e, f, g, h, pg.h)
    measured_on(pg, R, x)
    return pg.fig


# ---------------------------------------------------------------- main

FIGS = {"fig1_nomos_benchmark_plate": make_fig1, "fig2_nomos_scaling_calibration": make_fig2}


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=here, help="folder with the results JSON files (default: beside this script)")
    ap.add_argument("--out-dir", type=Path, default=here, help="where to write the plates (default: beside this script)")
    a = ap.parse_args()
    set_style()
    R = Results(a.data_dir)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for name, make in FIGS.items():
        fig = make(R)
        fig.savefig(a.out_dir / f"{name}.png", dpi=300)
        fig.savefig(a.out_dir / f"{name}.pdf", metadata={"CreationDate": None})
        plt.close(fig)
        print(f"wrote {name}.png and {name}.pdf")


if __name__ == "__main__":
    main()
