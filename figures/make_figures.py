#!/usr/bin/env python3
"""Draw the two nomos benchmark plates from the benchmark results stored beside this script.

Every plotted value, and every count, mean or win/loss total written on the plates, is
computed from those files. Headline totals are recomputed from the per-dataset rows and
checked against the stored summary before anything is drawn, and a title that states a
finding is checked against the numbers it rests on.

    python3 figures/make_figures.py

reads figures_v290_provenance.json from the folder this script is in and writes there.
The v2.8.0 and v2.6.0 scores come from figures_v280_provenance.json, the results file of
the v2.8.0 release; the number of links behind each direction score and the full incumbent
table come from figures_v260_provenance.json; the number of links planted in the CLR test
comes from figures_v250_provenance.json. --provenance, --previous, --older, --oldest and
--out-dir change these paths.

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
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

NEW, MID, OLD, INC, REST = "#22337F", "#5B8DD6", "#8E949E", "#E0921A", "#B4B9C2"
MID_TXT, OLD_TXT, INC_TXT, BAD = "#2F62AD", "#5F646D", "#8F5B08", "#B83227"
INK, MUTED, RULE, BAND, CLEAR = "#1E1E1E", "#565B64", "#C9CDD4", "#F4F5F8", "#E9ECF6"
PINK, PINK_TXT, ZONE = "#F5D5D0", "#8E1F16", "#F7E3DF"
FS, FS_SMALL, FS_TITLE = 8.4, 7.8, 9.8
TIE = 0.02  # an accuracy within 2% of the best incumbent counts as a tie
GiB = 1024  # MiB

NAME = {"new": "v2.9.0", "mid": "v2.8.0", "old": "v2.6.0"}
TONE = {"new": NEW, "mid": MID_TXT, "old": OLD_TXT}
TAG = {"new": "v290", "mid": "v280", "old": "v260"}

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
BMMC, JACKSON = "neurips2021_bmmc_multidonor", "jackson2020_yeast_sc"
FOLD = [("auprc_ratio", "mean_auprc_ratio", ("AUPRC",)), ("epr", "mean_epr", ("overall",)),
        ("wT_epr", "mean_wT_epr", ("per", "target")), ("wR_epr", "mean_wR_epr", ("per", "regulator"))]
FRAC = [("dir_acc", "mean_dir_acc", ("Edge", "direction")), ("auroc", "mean_auroc", ("overall",)),
        ("wT_auroc", "mean_wT_auroc", ("per", "target")), ("wR_auroc", "mean_wR_auroc", ("per", "regulator"))]
BEST = {"epr": "best_epr", "auprc_ratio": "best_apr"}


# ---------------------------------------------------------------- data

class Results:
    def __init__(self, path, previous, older, oldest):
        d, m, p, o = (json.loads(Path(f).read_text()) for f in (path, previous, older, oldest))
        assert [f["version"] for f in (d, m)] == ["2.9.0", "2.8.0"]
        self.d, self.mid = d, m
        self.run = {"new": {"per_dataset": d["open13_per_dataset"], "summary": d["open13_summary"]},
                    "mid": m["v2_8_0_same_harness"], "old": m["v2_6_0_same_harness"]}
        self.pair, self.sep = d["paired_v280_vs_v290"], d["matched_v260_vs_v290_reference"]
        self.inc, self.best = p["open_incumbents_batch1"], m["best_incumbent_per_dataset"]
        self.pairs = p["dir_n_pairs_all13"]
        self.planted = o["paired_signed_arm_depth_34cfg_l4"]["v2_5_0"]["planted_clr_r0.5"]["total_true"]
        self.ids = [k for _, ks in GROUPS for k in ks]
        self.real = [k for k in self.ids if k not in SIMULATED]
        for r in self.run.values():
            assert set(r["per_dataset"]) == set(self.ids) == set(self.best) == set(self.pairs)
        for k in ("v2_6_0_same_harness", "best_incumbent_per_dataset"):
            assert m[k] == p[k], k  # the two files describe the same earlier runs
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

    def rivals(self, key, metric):
        """Score of every incumbent that finished on a dataset and has this score."""
        return {m: r[metric] for m, r in self.inc[key]["methods"].items() if r["status"] == "ok" and metric in r}

    def top(self, key, metric):
        return max(self.rivals(key, metric).values())

    def outcome(self, key, metric, run="new"):
        """Win, tie or loss against the best incumbent; a tie is a difference within 2% (or 0.01)."""
        a, b = self.v(run, key, metric), self.top(key, metric)
        tol = max(0.01, TIE * max(abs(a), abs(b)))
        return "win" if a - b > tol else "loss" if b - a > tol else "tie"

    def tally(self, metric, run="new"):
        o = [self.outcome(k, metric, run) for k in self.ids]
        return o.count("win"), o.count("tie"), o.count("loss")

    def _check(self):
        wtl = {"new": ("wtl_epr", "wtl_apr")}
        for r, data in self.run.items():
            for metric, field, _ in FOLD + FRAC:
                assert abs(self.mean(r, metric) - data["summary"][field]) < 2e-4, (r, field)
            for metric, field in zip(("epr", "auprc_ratio"), wtl.get(r, ("wtl_epr_vs_best_inc", "wtl_apr_vs_best_inc"))):
                assert "/".join(map(str, self.tally(metric, r))) == data["summary"][field], (r, field)
        for k in self.ids:
            assert set(self.inc[k]["methods"]) == set(self.mid["evaluated_incumbents"])
            assert {r["status"] for r in self.inc[k]["methods"].values()} <= {"ok", "timeout"}
            assert all(metric in r for r in self.inc[k]["methods"].values() if r["status"] == "ok" for metric in ("epr", "auprc_ratio", "auroc", "dir_acc"))
            for metric, best in BEST.items():
                ok = self.rivals(k, metric)
                assert abs(max(ok.values()) - self.best[k][best]) < 1e-9, (k, metric)
                assert abs(ok[self.best[k][best + "_method"]] - max(ok.values())) < 1e-9, (k, metric)
        both = [r for g in (self.pair["matched_l40s_runs"], self.sep["l40s"]) for run in g.values() for r in run.values()]
        both += [r for run in self.pair["matched_l4_scale"].values() for r in run.values() if isinstance(r, dict)]
        both += [self.pair["matched_l4_open13"][r] for r in ("v280", "v290")]
        assert all(abs(r["host_mib"] + r["vram_mib"] - r["combined_mib"]) < 0.11 for r in both)
        for k, run in self.pair["matched_l40s"].items():  # the short and the full table of the same runs agree
            for r, row in run.items():
                assert row == [self.pair["matched_l40s_runs"][k][r][f] for f in ("fit_s", "proc_s", "combined_mib")]
        o13 = self.pair["matched_l4_open13"]
        for r in ("v280", "v290"):
            assert abs(sum(o13["times_" + r].values()) - o13[r + "_tot_fit_s"]) < 0.02 and o13[r]["calls"] == o13["v280"]["calls"]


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


def signed(x, digits=None):
    digits = (1 if abs(x) >= 1 else 2) if digits is None else digits
    s = f"{x:+.{digits}f}"
    return (s if float(s) else "0").replace("-", "\u2212")


def times(a, b, digits=2):
    """How many times larger the first value is."""
    return f"{a / b:.{digits}f}\u00d7"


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


def m_mid(ax, x, y, s=54, **kw):
    ax.scatter(x, y, s=s, facecolor="none", edgecolor=MID, linewidth=1.5, zorder=5.6, clip_on=False, **kw)


def m_old(ax, x, y, s=92, **kw):
    """An open square around the ring, so that three equal values are all visible."""
    ax.scatter(x, y, s=s, marker="s", facecolor="none", edgecolor=OLD, linewidth=1.1, zorder=5.4, clip_on=False, **kw)


def m_inc(ax, x, y, s=190, **kw):
    """A tick taller than the other marks: the bar to beat, visible where a version ties with it."""
    ax.scatter(x, y, s=s, marker="|", color=INC, linewidth=2.4, zorder=5.8, clip_on=False, **kw)


def m_rest(ax, x, y, s=9, **kw):
    ax.scatter(x, y, s=s, color=REST, linewidth=0, zorder=2.5, clip_on=False, **kw)


def m_all(ax, x, y, s=24, **kw):
    ax.scatter(x, y, s=s, marker="D", facecolor="white", edgecolor=NEW, linewidth=1.1, zorder=5.5, clip_on=False, **kw)


MARK = {"new": m_new, "mid": m_mid, "old": m_old}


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


# ---------------------------------------------------------------- figure 1

def fig1_datasets(pg, R, x, y, unit=0.215):
    """A: every dataset against the incumbents on that dataset, by two measures."""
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
    blocks = [("epr", lab + 0.14, 1.98, (1.05, 50), [2, 5, 10, 20, 40], "Early precision ratio"),
              ("auprc_ratio", lab + 3.96, 1.66, (0.95, 33), [1, 2, 5, 10, 20], "AUPRC ratio")]
    for metric, x0, w, lim, ticks, label in blocks:
        ax = pg.axes(x + x0, y, w, H)
        ax.set_xscale("log"); ax.set_xlim(*lim); ax.set_ylim(total, 0); bare_y(ax)
        name_x, gain_x = x0 + w + 0.12, x0 + w + 1.55
        for k, yy in slots:
            best, new, out = R.best[k][BEST[metric]], R.v("new", k, metric), R.outcome(k, metric)
            top = R.best[k][BEST[metric] + "_method"]
            rest = [s for m, s in R.rivals(k, metric).items() if m != top]
            assert lim[0] < min(rest) and max(rest) <= best + 1e-9
            m_rest(ax, rest, [yy] * len(rest))
            ax.plot([best, new], [yy, yy], color=tone[out], lw=2.4, alpha=0.32, solid_capstyle="butt", zorder=2)
            m_inc(ax, best, yy)
            for run in ("old", "mid", "new"):
                MARK[run](ax, R.v(run, k, metric), yy)
            back.text(name_x, yy, METHOD.get(top, top), color=INC_TXT, va="center", fontsize=FS_SMALL)
            back.text(gain_x, yy, signed(new - best), color=tone[out], ha="right", va="center", fontsize=FS_SMALL,
                      fontweight="normal" if out == "tie" else "bold")
        head = bands[0][1] + 0.55
        back.text(name_x, head, "Best incumbent", fontsize=FS_SMALL, color=MUTED, va="center")
        back.text(gain_x, head, "Gain", fontsize=FS_SMALL, color=MUTED, ha="right", va="center")
        log_ticks(ax.xaxis, ticks); ax.set_xlabel(f"{label}, fold over random (log scale)", labelpad=3)
    n = len(R.ids)
    (w, t, l), (aw, at, al) = R.tally("epr"), R.tally("auprc_ratio")
    assert l == 0 and w + t == n and all(R.tally("epr", r) == (w, t, l) and R.tally("auprc_ratio", r) == (aw, at, al) for r in ("mid", "old"))
    gain = [R.v("new", k, "epr") - R.best[k]["best_epr"] for k in R.ids]
    lo, hi = boot_mean_ci(gain)
    pg.title(x, y - 0.5, "A", f"Early precision beats the best incumbent on {w} of {n} benchmarks and ties on the other {t}",
             f"Mean early precision ratio {R.mean('new', 'epr'):.2f} against {np.mean([R.best[k]['best_epr'] for k in R.ids]):.2f} "
             f"for the best incumbent on each dataset: mean gain {signed(np.mean(gain), 2)} (95% CI {lo:.1f} to {hi:.1f}). Tie: within {100 * TIE:.0f}%.",
             f"On AUPRC (mean ratio {R.mean('new', 'auprc_ratio'):.2f}), {some(aw, 'win', 'wins')}, {some(at, 'tie', 'ties')} and {some(al, 'loss', 'losses')}. "
             f"The counts are the same in all three versions.")
    return y + H


def fig1_rows(R, unit):
    """Vertical positions shared by panels B and C: one row per dataset, a gap between groups, then the summary."""
    ys, pos = {}, 0.55
    for _, keys in GROUPS:
        for k in keys:
            ys[k] = pos * unit; pos += 1
        pos += 0.4
    return ys, pos * unit


def fig1_direction(pg, R, x, y, unit=0.2):
    """B: share of regulator-to-regulator links pointed the right way, on every dataset."""
    lab, x0, pw = 1.42, 1.98, 1.12
    ys, end = fig1_rows(R, unit)
    rows = [(R.short(k), [k], ys[k]) for k in R.ids]
    rows += [(f"Mean, {len(R.real)} real", R.real, end), (f"{len(SIMULATED)} simulated", SIMULATED, end + unit), (f"all {len(R.ids)}", R.ids, end + 2 * unit)]
    H = end + 2.6 * unit
    T = pg.canvas(x, y, 4.3, H)
    ax = pg.axes(x + x0, y, pw, H)
    ax.set_xlim(0.34, 1.03); ax.set_ylim(H, 0); bare_y(ax)
    ax.axvspan(0.34, 0.5, color=ZONE, lw=0, zorder=0); ax.axvline(0.5, color=BAD, lw=0.9, zorder=1)
    clear, side = {}, dict(va="center_baseline", fontsize=FS_SMALL)
    for name, keys, yy in rows:
        score, n = R.mean("new", "dir_acc", keys), sum(R.pairs[k] for k in keys)
        for r in ("old", "mid", "new"):
            MARK[r](ax, R.mean(r, "dir_acc", keys), yy)
        T.text(lab, yy, name, ha="right", va="center_baseline", fontsize=FS)
        T.text(x0 - 0.08, yy, nice(n), ha="right", color=MUTED, **side)
        T.text(x0 + pw + 0.46, yy, f"{score:.{3 if len(keys) == 1 else 4}f}", ha="right", color=NEW, fontweight="bold", **side)
        if len(keys) == 1:
            lo, hi = wilson(score * n, n)
            clear[keys[0]] = lo > 0.5
            ax.plot([lo, hi], [yy, yy], color=NEW, lw=1.0, zorder=3.5, solid_capstyle="butt")
            T.text(x0 + pw + 1.08, yy, f"{lo:.2f}\u2013{hi:.2f}", ha="right", color=MUTED, **side)
    for xx, text in ((x0 - 0.08, "Links"), (x0 + pw + 0.46, NAME["new"]), (x0 + pw + 1.08, "95% CI")):
        T.text(xx, -0.05, text, ha="right", va="baseline", fontsize=FS_SMALL, color=MUTED)
    T.plot([0.3, x0 + pw + 1.08], [end - 0.62 * unit] * 2, color=RULE, lw=0.8)
    ax.set_xticks([0.4, 0.6, 0.8, 1.0]); ax.set_xlabel("Share of links pointed\nthe right way", labelpad=3)
    n, m = len(R.ids), len(R.real)
    assert min(R.v("new", k, "dir_acc") for k in R.ids) > 0.5
    assert all(R.v("new", k, "dir_acc") == R.v(r, k, "dir_acc") for k in R.ids for r in ("mid", "old"))
    pg.title(x, y - 0.76, "B", f"Direction is above chance on all {n}",
             f"The 95% CI (thin line) clears chance, 0.5, on {sum(clear[k] for k in R.ids)} of {n} and",
             f"on {sum(clear[k] for k in R.real)} of the {m} real sets, some of which have few links.",
             "All scores are the same in all three versions.")
    return y + H


def fig1_fit_time(pg, R, x, y, w, unit=0.2):
    """C: fit time of every dataset on one GPU, against each earlier version in its own paired run."""
    ys, end = fig1_rows(R, unit)
    H, pw = end + 0.6 * unit, 1.2
    T = pg.canvas(x, y, w, H)
    ax = pg.axes(x, y, pw, H)
    ax.set_xscale("log"); ax.set_xlim(0.2, 30); ax.set_ylim(H, 0); bare_y(ax)
    p, s = R.pair["matched_l4_open13"], R.sep["l4_open13"]
    mid, new, old, new2 = p["times_v280"], p["times_v290"], s["v260"]["times"], s["v290"]["times"]
    side = dict(va="center_baseline", fontsize=FS_SMALL)
    c1, r1, c2, r2 = pw + 0.52, pw + 1.52, pw + 2.12, w
    third = lambda v: fixed(v, 3 if v < 1 else 2 if v < 10 else 1)  # three figures
    rows = [(ys[k], mid[k], new[k], old[k], new2[k]) for k in R.ids]
    rows.append((end, p["v280_tot_fit_s"], p["v290_tot_fit_s"], s["v260"]["tot_fit_s"], s["v290"]["tot_fit_s"]))
    for i, (yy, a, b, c, e) in enumerate(rows):
        ax.axhline(yy, color="#E9EAEE", lw=0.8, zorder=0.5) if i < len(R.ids) else None
        if i < len(R.ids):
            ax.plot([a, b], [yy, yy], color=NEW, lw=2.4, alpha=0.32, solid_capstyle="butt", zorder=2)
            m_mid(ax, a, yy); m_new(ax, b, yy)
        for cx, u, v, color in ((c1, a, b, MID_TXT), (c2, c, e, OLD_TXT)):
            T.text(cx, yy, "\u2192", ha="center", color=MUTED, **side)
            T.text(cx - 0.08, yy, third(u), ha="right", color=color, **side)
            T.text(cx + 0.08, yy, third(v), ha="left", color=NEW, fontweight="bold", **side)
        less = 100 * (1 - b / a)
        T.text(r1, yy, "level" if b == a else f"{less:.0f}% less", ha="right", color=MUTED if b == a else NEW, fontweight="normal" if b == a else "bold", **side)
        T.text(r2, yy, times(c, e), ha="right", color=NEW if e < c else BAD, fontweight="bold", **side)
    T.text(pw - 0.02, end, f"Total of all {len(R.ids)}", ha="right", va="center_baseline", fontsize=FS_SMALL, color=INK)
    T.plot([0, w], [end - 0.62 * unit] * 2, color=RULE, lw=0.8)
    for cx, a, b, head in ((c1, pw + 0.12, r1, f"Run with {NAME['mid']} (s)"), (c2, pw + 1.72, r2, f"Run with {NAME['old']} (s)")):
        T.text((a + b) / 2, -0.05, head, ha="center", va="baseline", fontsize=FS_SMALL, color=MUTED)
    log_ticks(ax.xaxis, [0.3, 1, 3, 10, 30]); ax.set_xlabel("Fit time (s, log scale)", labelpad=3)
    n, faster, level = len(R.ids), sum(new[k] < mid[k] for k in R.ids), sum(new[k] == mid[k] for k in R.ids)
    slow = [k for k in R.ids if new2[k] >= old[k]]
    assert faster + level == n and set(slow) == {JACKSON, BMMC} and n - len(slow) == s["v290"]["wins_of_13"]
    pg.title(x, y - 0.76, "C", f"No GPU fit is slower than in {NAME['mid']}, and {faster} of {n} are faster",
             f"One L4 GPU, one run each: {level} are level, and all {n} took {seconds(p['v280_tot_fit_s'])} s,",
             f"now {seconds(p['v290_tot_fit_s'])} s. In a separate run {n - len(slow)} of {n} beat {NAME['old']}; Jackson and",
             "bone marrow do not (red). Rows are the datasets of panel B.")
    return y + H


def fig1_scores(pg, R, x, y, w, unit=0.215):
    """D: all eight scores on every dataset against the best incumbent on that score, and how far link weights move."""
    lab, gap, cw, head, sep = 1.42, 0.12, 0.455, 0.8, 0.09
    cols = [(m, h, lab + i * cw, True) for i, (m, _, h) in enumerate(FOLD)]
    cols += [(m, h, lab + gap + (4 + i) * cw, False) for i, (m, _, h) in enumerate(FRAC)]
    grid = len(R.ids) * unit + 2 * sep
    H = head + grid + 0.4 + 4 * unit
    ax = pg.canvas(x, y, w, H)
    for x0, text, sub in ((lab, "Fold over random", "Early precision"), (lab + gap + 4 * cw, "Share, 0 to 1", "AUROC")):
        for a, b, yy, label, kw in ((0, 4, 0.09, text, dict(fontweight="bold", color=MUTED)), (1, 4, 0.36, sub, dict(color=INK))):
            ax.text(x0 + (a + b) / 2 * cw, yy, label, ha="center", va="baseline", fontsize=FS_SMALL, **kw)
            ax.plot([x0 + a * cw + 0.05, x0 + b * cw - 0.05], [yy + 0.07] * 2, color=RULE, lw=0.8)
    for m, lines, x0, _ in cols:
        for i, line in enumerate(lines):
            ax.text(x0 + cw / 2, head - 0.06 - 0.13 * (len(lines) - 1 - i), line, ha="center", va="baseline", fontsize=7.0, color=INK)

    # right-hand block: how far link weights move between versions, and between a CPU and a GPU
    moved, parity = R.pair["matched_l4_open13"]["weight_difference"], R.d["cpu_vs_native_cuda_parity_spot6"]
    calls = {r: R.pair["matched_l4_open13"][r]["calls"] for r in ("v280", "v290")}
    assert set(moved) == set(R.ids) and set(parity) < set(R.ids) and calls["v280"] == calls["v290"]
    assert R.pair["matched_l4_open13"]["flips"] == 0 and not any(v["flips"] for v in parity.values())
    px, pw, zero, lim = 5.4, 1.42, 3e-16, (1.2e-16, 1e-6)
    bx = pg.axes(x + px, y + head, pw, grid)
    bx.set_xscale("log"); bx.set_xlim(*lim); bx.set_ylim(grid, 0); bare_y(bx)
    single = np.finfo(np.float32).eps
    bx.axvline(single, color=OLD, lw=0.9, ls=(0, (3, 2)), zorder=1)
    bx.xaxis.set_major_locator(FixedLocator([zero, 1e-13, 1e-10, 1e-7])); bx.xaxis.set_minor_locator(NullLocator())
    bx.set_xticklabels(["0", *(f"10$^{{\\minus {n}}}$" for n in (13, 10, 7))])
    bx.set_xlabel("Largest change in any\nlink weight (log scale)", labelpad=2)
    ax.text((px + w) / 2, 0.09, "How far weights and calls move", ha="center", va="baseline", fontsize=FS_SMALL, fontweight="bold", color=MUTED)
    ax.plot([px, w], [0.16] * 2, color=RULE, lw=0.8)
    pg.key(x + px, y + 0.4, [(m_new, f"{NAME['mid']} to {NAME['new']}", INK), (m_all, f"CPU to GPU ({len(parity)} sets)", INK)], gap=0.14)
    c_call, c_flip, c_ref = px + pw + 0.42, px + pw + 0.92, w
    for cx, lines in ((c_call, ("Links", "called")), (c_flip, ("Calls", "differ")), (c_ref, ("Not in the", "reference"))):
        for i, line in enumerate(lines):
            ax.text(cx, head - 0.06 - 0.13 * (1 - i), line, ha="right", va="baseline", fontsize=7.2, color=INK)

    look = {"win": (mix(NEW, 0.13), NEW, "normal"), "tie": ("#F4F5F7", MUTED, "normal"), "loss": (PINK, PINK_TXT, "bold")}
    yy, out, big, judged = head, {}, [], {}
    for _, keys in GROUPS:
        for k in keys:
            mid = yy + unit / 2
            ax.text(lab - 0.07, mid, R.short(k), ha="right", va="center_baseline", fontsize=FS)
            for m, _, x0, rel in cols:
                v = R.v("new", k, m)
                assert v == R.v("mid", k, m)
                out[k, m] = R.outcome(k, m)
                fill, color, weight = look[out[k, m]]
                ax.add_patch(Rectangle((x0 + 0.01, yy + 0.01), cw - 0.02, unit - 0.02, fc=fill, ec="none"))
                ax.text(x0 + cw / 2, mid, fixed(v, 1 if v >= 100 else 2) if rel else fixed(v, 3), ha="center", va="center_baseline", fontsize=7.4, color=color, fontweight=weight, zorder=5)
                if abs(v / R.v("old", k, m) - 1) > 1e-3:
                    big.append((k, m))
                    ax.add_patch(Rectangle((x0 + 0.015, yy + 0.015), cw - 0.03, unit - 0.03, fc="none", ec=INK, lw=1.1, zorder=6))
            bx.axhline(mid - head, color="#E3E5EA", lw=0.8, zorder=0.5)
            m_new(bx, moved[k]["max_dw"] or zero, mid - head)
            if k in parity:
                m_all(bx, parity[k]["max_dw"], mid - head, s=20)
            row = R.run["new"]["per_dataset"][k]
            n, miss = int(row["fdr_calls"]), round(row["fdr_calls"] * row["fdr_fdp"])
            assert abs(row["fdr_calls"] * row["fdr_fdp"] - miss) < 1e-3 * max(n, 1) and all(R.run[r]["per_dataset"][k][f] == row[f] for r in ("mid", "old") for f in ("fdr_calls", "fdr_fdp"))
            if n:
                judged[k] = miss / n
            ax.text(c_call, mid, str(calls["v290"][k]), ha="right", va="center_baseline", fontsize=FS_SMALL, color=INK)
            ax.text(c_flip, mid, "0", ha="right", va="center_baseline", fontsize=FS_SMALL, color=NEW, fontweight="bold")
            ax.text(c_ref, mid, f"{miss} of {n}" if n else "\u2013", ha="right", va="center_baseline", fontsize=FS_SMALL, color=INK if n else MUTED)
            yy += unit
        yy += sep
    bx.text(single, -0.05, "single-precision step", ha="right", va="baseline", fontsize=7.0, color=OLD_TXT)
    yy += 0.2
    ax.text(0, yy - 0.05, f"Mean of {len(R.ids)}", ha="left", va="baseline", fontsize=FS_SMALL, fontweight="bold", color=MUTED)
    ax.plot([0, lab + gap + 8 * cw], [yy] * 2, color=RULE, lw=0.8)
    for r in ("best", "old", "mid", "new"):
        bold, color = ("bold" if r == "new" else "normal"), TONE.get(r, INC_TXT)
        ax.text(lab - 0.07, yy + unit / 2 + 0.02, "Best incumbent" if r == "best" else f"nomos {NAME[r]}", ha="right", va="center_baseline", fontsize=FS, color=color, fontweight=bold)
        for m, _, x0, rel in cols:
            v = np.mean([R.top(k, m) for k in R.ids]) if r == "best" else R.mean(r, m)
            ax.text(x0 + cw / 2, yy + unit / 2 + 0.02, f"{v:.{2 if rel else 4}f}", ha="center", va="center_baseline",
                    fontsize=7.4 if rel else 7.0, color=color, fontweight=bold)
        yy += unit
    count = {o: list(out.values()).count(o) for o in look}
    assert sorted(big) == [(BMMC, "epr"), (BMMC, "wR_epr")]
    most = sum(v > 0.5 for v in judged.values())
    small = max(abs(R.v("new", k, m) / R.v("old", k, m) - 1) for k in R.ids for m, *_ in cols if (k, m) not in big)
    assert small < 5e-4 and max(moved[k]["max_dw"] for k in R.ids) < 1e-10 > max(v["max_dw"] for v in parity.values())
    lacking = [(k, m) for k in R.ids for m, r in R.inc[k]["methods"].items() if r["status"] == "ok" and "wT_epr" not in r]
    assert len(lacking) == 2 and lacking[0][1] == lacking[1][1]
    (a, b), (c, e) = ([R.v(r, BMMC, m) for r in ("old", "new")] for m in ("epr", "wR_epr"))
    pg.title(x, y - 0.98, "D", f"All {len(out)} scores equal those of {NAME['mid']}; {count['win']} lead the best incumbent, {count['tie']} tie and {count['loss']} trail",
             f"Each score is set against the best incumbent on that score and dataset: blue leads, gray ties (within {100 * TIE:.0f}% or 0.01), red trails.",
             f"Outlined: the only two scores that differ from {NAME['old']} by more than 0.05%, both on bone marrow ({a:.2f} to {b:.2f} overall, {c:.2f} to {e:.2f} per regulator).",
             f"Right: links called at a 5% false discovery rate. Of the calls a reference can judge, most are not in it on {most} of {len(judged)} benchmarks; references are",
             f"incomplete. {lacking[0][1]} has no per-target or per-regulator scores on {R.short(lacking[0][0])} and {R.short(lacking[1][0]).split(',')[0]}.")
    return y + H


def make_fig1(R):
    pg = Page(9.0, 16.85)
    x, n_inc = 0.14, len(R.mid["evaluated_incumbents"])
    pg.text(x, 0.3, f"nomos {NAME['new']}: the accuracy of {NAME['mid']} on {len(R.ids)} open benchmarks, in less time", fontsize=13, fontweight="bold")
    pg.key(x + 0.01, 0.56, [(m_new, f"nomos {NAME['new']}", NEW), (m_mid, f"nomos {NAME['mid']}", MID_TXT), (m_old, f"nomos {NAME['old']}", OLD_TXT),
                            (m_inc, "best incumbent per dataset", INC_TXT), (m_rest, f"other incumbents ({n_inc} in all; some timed out)", MUTED)], gap=0.17)
    bottom = fig1_datasets(pg, R, x, 1.52)
    y2 = bottom + 1.42
    b = fig1_direction(pg, R, x, y2)
    c = fig1_fit_time(pg, R, x + 4.5, y2, pg.w - 2 * x - 4.5)
    d = fig1_scores(pg, R, x, max(b, c) + 1.72, pg.w - 2 * x)
    assert d < pg.h - 0.05, (b, c, d, pg.h)
    return pg.fig


# ---------------------------------------------------------------- figure 2

ROW_H = 0.185
PAIR = ("mid", "new")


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

    def section(self, y, text):
        self.ax.text(0, y, text, va="baseline", fontsize=FS_SMALL, fontweight="bold", color=MUTED)

    def version(self, x, y, run):
        self.head(x, y, NAME[run], fontsize=FS, fontweight="bold", color=TONE[run])

    def change(self, x, y, a, b, fmt, color, size=FS_SMALL):
        """Earlier value, arrow, value now."""
        self.label(x, y, "\u2192", ha="center", color=MUTED, fontsize=size)
        self.label(x - 0.08, y, fmt(a), color=color, fontsize=size)
        self.label(x + 0.08, y, fmt(b), ha="left", fontsize=size, fontweight="bold", color=NEW)


def verdict(a, b, flat=0.02):
    """Color of a ratio of an earlier value to the value now: better, level (within 2%) or worse."""
    return INK if abs(a / b - 1) < flat else NEW if a > b else BAD


def fig2_cpu(pg, R, x, y, w, unit=0.185):
    """A: peak memory and time of the same CPU fits, on the same kind of machine."""
    names = {**{f"dream4_net{i}": f"DREAM4 network {i}" for i in range(1, 6)}, "dream5_net1": "DREAM5 network 1", "dream5_net3": f"DREAM5, {ECOLI}",
             "dream5_net4": f"DREAM5, {SCER}", "papalexi": "Papalexi, THP-1", "frangieh_218k": "Frangieh, melanoma", "synth_10k": "Data with no links", "synth_150k": "Data with no links"}
    runs, near = R.sep["cpu_16vcpu"], R.pair["matched_16vcpu_spot_cpu"]
    assert set(runs) == set(names) and set(near) == {"10k", "150k"}
    first = sorted(runs.items(), key=lambda r: (r[1]["n"], r[1]["g"], r[0]))
    rows = [(names[k], v["n"], v["g"], v["v260"], v["v290"], "old") for k, v in first]
    rows += [("Data with no links", runs["synth_" + k]["n"], runs["synth_" + k]["g"], near[k]["v280"], near[k]["v290"], "mid") for k in ("10k", "150k")]
    gap = 1.55  # rows of space between the two comparisons
    pos = [i + 0.5 + gap * (r[5] == "mid") for i, r in enumerate(rows)]
    h = (pos[-1] + 0.6) * unit
    T = Table(pg, x, y, w, h)
    at = lambda i: pos[i] * unit - ROW_H / 2
    for i, (name, n, g, *_) in enumerate(rows):
        T.label(1.36, at(i), name); T.label(2.5, at(i), f"{nice(n)} \u00d7 {nice(g)}", color=MUTED, fontsize=FS_SMALL)
    T.head(2.5, 0, "Cells \u00d7 genes", ha="right")
    cut = (len(first) + 0.35) * unit
    T.ax.plot([0, w], [cut] * 2, color=RULE, lw=0.8)
    T.section(cut + 0.17, f"Run with {NAME['mid']}")
    blocks = [("vmhwm_mib", 2.62, 1.22, (105, 60000), [200, 2000, 20000], "Peak memory (MiB, log scale)", "Less memory", "MiB", mib),
              ("tot_s", 5.48, 1.08, (0.4, 520), [1, 10, 100], "Time, start to finish (s, log scale)", "Speed-up", "Seconds", seconds)]
    gains = {}
    for field, x0, aw, lim, ticks, label, gain, unit_name, fmt in blocks:
        ax = pg.axes(x + x0, y, aw, h)
        ax.set_xscale("log"); ax.set_xlim(*lim); ax.set_ylim(h / unit, 0); bare_y(ax)
        for i, (*_, a, b, r) in enumerate(rows):
            ax.plot([b[field], a[field]], [pos[i]] * 2, color=NEW, lw=2.4, alpha=0.32, solid_capstyle="butt", zorder=2)
            (m_old if r == "old" else m_mid)(ax, a[field], pos[i], s=46); m_new(ax, b[field], pos[i])
            cx = x0 + aw + 0.52
            T.change(cx, at(i), a[field], b[field], fmt, TONE[r])
            T.label(cx + 1.0, at(i), times(a[field], b[field]), color=verdict(a[field], b[field]), fontweight="bold")
        gains[field] = [a[field] / b[field] for *_, a, b, r in rows if r == "old"]
        T.head(x0 + aw + 1.52, 0, gain, ha="right"); T.head(x0 + aw + 0.52, 0, unit_name)
        log_ticks(ax.xaxis, ticks, lambda v: nice(round(v))); ax.set_xlabel(label, labelpad=3)
    gains["fit_s"] = [a["fit_s"] / b["fit_s"] for *_, a, b, r in rows if r == "old"]
    for i, (*_, a, b, r) in enumerate(rows):
        T.label(w, at(i), times(a["fit_s"], b["fit_s"]), color=INK, fontsize=FS_SMALL)
        if r == "mid":
            assert all(abs(a[f] / b[f] - 1) < 0.02 for f in ("fit_s", "tot_s", "vmhwm_mib")) and a["calls"] == b["calls"] == 0
    T.head(w, 0, "Fit alone", ha="right")
    m, t, f = (gains[k] for k in ("vmhwm_mib", "tot_s", "fit_s"))
    moved = {k: (v["v260"]["calls"], v["v290"]["calls"]) for k, v in first if v["v260"]["calls"] != v["v290"]["calls"]}
    assert min(m) > 1 and min(t) > 2 and min(f) > 1 and list(moved) == ["papalexi", "frangieh_218k"]
    (p0, p1), (f0, f1) = moved.values()
    pg.title(x, y - 0.82, "A", f"On a CPU, runs finish {min(t):.2f} to {max(t):.2f} times faster than {NAME['old']} and need up to {max(m):.2f} times less memory",
             f"The same kind of machine (AMD, 16 virtual cores), one run each, {NAME['new']} with PyTorch absent. Start to finish includes loading; the fit alone is {min(f):.2f} to",
             f"{max(f):.2f} times faster. {NAME['new']} calls {p1} links on Papalexi and {f1} on Frangieh, {NAME['old']} {p0} and {f0}; other calls agree. These {len(first)} runs used a pre-release build.",
             f"Below the line, the release code next to {NAME['mid']}: time and memory are level.")
    return y + h


def bars(pg, x, y, w, rows, unit, fmt, text_w=0.62):
    """Horizontal bars from zero with their values; rows are (vertical position, run, value)."""
    top = max(v for _, _, v in rows)
    end = max(p for p, _, _ in rows) + 1
    ax = pg.axes(x, y, w - text_w, end * unit)
    ax.set_xlim(0, top); ax.set_ylim(end, 0); ax.set_yticks([]); ax.set_xticks([])
    for side in ("bottom", "left"):
        ax.spines[side].set_visible(False)
    for p, r, v in rows:
        ax.plot([0, 0], [p, p + 1], color="#3A3A3A", lw=0.8, zorder=3, clip_on=False)
        ax.barh(p + 0.5, v, height=0.78, color={"new": NEW, "mid": MID, "old": OLD}[r], zorder=2)
        ax.annotate(fmt(v), (v, p + 0.5), (4, 0), textcoords="offset points", va="center_baseline", fontsize=FS_SMALL, color=TONE[r], fontweight="bold" if r == "new" else "normal")


def fig2_wide(pg, R, x, y, w, unit=0.19):
    """B: fit time and total memory on the widest data, next to each earlier version, on two GPUs."""
    key = "wide_5k_36601"
    near = {"L4": R.pair["matched_l4_scale"][key], "L40S": R.pair["matched_l40s_runs"][key]}
    far = {"L4": R.sep["l4_scale"][key], "L40S": R.sep["l40s"][key]}
    lab, gap, half = 0.62, 0.16, w / 2
    pw = (half - lab - gap - 0.2) / 2
    pos = [0, 1, 3.05, 4.05]
    gain = {}
    for j, gpu in enumerate(near):
        x0 = x + j * (half + 0.04)
        runs = [("mid", near[gpu]["v280"]), ("new", near[gpu]["v290"]), ("old", far[gpu]["v260"]), ("new", far[gpu]["v290"])]
        assert all(v["calls"] == 0 for _, v in runs)
        for bx, head in ((x0, f"NVIDIA {gpu} GPU, fit time"), (x0 + lab + pw + gap, "Host RAM and GPU memory")):
            pg.text(bx, y - 0.02, head, fontsize=FS_SMALL, fontweight="bold", color=MUTED)
        for p, (r, _) in zip(pos, runs):
            pg.text(x0 + lab - 0.07, y + 0.22 + (p + 0.5) * unit, NAME[r], ha="right", va="center_baseline", fontsize=FS_SMALL, color=TONE[r], fontweight="bold" if r == "new" else "normal")
        for i, (f, fmt) in enumerate((("fit_s", lambda v: f"{seconds(v)} s"), ("combined_mib", lambda v: f"{mib(v)} MiB"))):
            bx = x0 + lab + i * (pw + gap)
            bars(pg, bx, y + 0.22, pw, [(p, r, v[f]) for p, (r, v) in zip(pos, runs)], unit, fmt, text_w=0.5 if i == 0 else 0.76)
            for (a, b), p in zip(((0, 1), (2, 3)), (pos[0], pos[2])):
                u, v = runs[a][1][f], runs[b][1][f]
                if i == 0:
                    text = f"{times(u, v)} faster" if u / v > 1.02 else "level" if abs(u / v - 1) < 0.02 else "slower"
                    gain[gpu, a] = u / v
                else:
                    text = f"{(u - v) / GiB:.2f} GiB less"
                pg.text(bx, y + 0.22 + p * unit - 0.045, text, fontsize=FS_SMALL, fontweight="bold", color=NEW if "l" not in text.split()[0] else INK)
    d4, d40 = near["L4"], far["L40S"]
    less = [(near[g]["v280"]["host_mib"] - near[g]["v290"]["host_mib"]) / GiB for g in near]
    more = [(near[g]["v290"]["vram_mib"] - near[g]["v280"]["vram_mib"]) / GiB for g in near]
    dw = d4["max_dw"]
    assert gain["L4", 0] > 2.9 and gain["L40S", 0] > 3 and 0.01 < dw < 0.1 and d40["v290"]["proc_s"] < d40["v260"]["proc_s"]
    assert abs(less[0] - less[1]) < 0.01 and 1 < more[0] < more[1]
    other = [v["max_dw"] for v in R.pair["matched_l4_open13"]["weight_difference"].values()] + [R.pair["matched_l4_scale"]["1m"]["max_dw"], R.pair["norman2019_parity"]["max_dw"]]
    assert max(other) < 1e-10
    shape = {k: (v["provenance"]["n_cells"], v["provenance"]["n_genes"]) for k, v in R.inc.items()}
    assert not any(1024 < n < g for n, g in shape.values())  # the route is for more genes than cells, above 1,024 cells
    pg.title(x, y - 1.06, "B", f"On the widest data, 5,000 cells \u00d7 36,601 genes, fits are {gain['L4', 0]:.2f} to {gain['L40S', 0]:.2f} times faster than in {NAME['mid']}",
             f"Each pair of bars was run together. Against {NAME['mid']}, host RAM falls by {less[0]:.1f} GiB and GPU memory rises by {more[0]:.1f} to {more[1]:.1f} GiB. On the L40S the fit takes",
             f"as long as in {NAME['old']}, but {NAME['new']} finishes sooner ({seconds(d40['v260']['proc_s'])} s to {seconds(d40['v290']['proc_s'])} s; pre-release build). The data hold cell groups but no links, and no version calls",
             f"any. Link weights do differ from {NAME['mid']}, by up to {dw:.3f}: {NAME['new']} solves wide data by another iterative route. The {len(R.ids)} benchmarks, 1M cells and",
             "Norman 2019 do not take that route, and there weights agree to within 10$^{\\minus 10}$.")
    return y + 0.22 + (pos[-1] + 1) * unit


def fig2_gpu(pg, R, x, y, w, unit=0.2):
    """C: time and memory of every paired GPU run, as a ratio to each earlier version."""
    p, s = R.pair, R.sep
    o13 = {r: {"fit_s": p["matched_l4_open13"][r + "_tot_fit_s"], "combined_mib": p["matched_l4_open13"][r + "_combined_mib"]} for r in ("v280", "v290")}
    s13 = {r: {"fit_s": s["l4_open13"][r]["tot_fit_s"], "combined_mib": s["l4_open13"][r]["combined_mib"]} for r in ("v260", "v290")}
    names = {"dream4_net1": "DREAM4 network 1", "dream5_net1_insilico": "DREAM5 network 1", BMMC: "NeurIPS, bone marrow", "1m": "1M cells \u00d7 2,000 genes", "wide_5k_36601": "5k cells \u00d7 36,601 genes"}
    groups = [("NVIDIA L4 GPU", [(f"All {len(R.ids)} benchmarks", o13, s13)] + [(names[k], p["matched_l4_scale"][k], s["l4_scale"][k]) for k in ("1m", "wide_5k_36601")]),
              ("NVIDIA L40S GPU", [(names[k], p["matched_l40s_runs"][k], s["l40s"][k]) for k in names])]
    assert set(names) == set(p["matched_l40s_runs"]) == set(s["l40s"])
    slots, pos = [], 0.0
    for head, runs in groups:
        slots.append((pos, head, None, None)); pos += 1
        for r in runs:
            slots.append((pos, *r)); pos += 1
        pos += 0.25
    h = (pos - 0.25) * unit
    T = Table(pg, x, y, w, h)
    lab, aw = 1.58, 1.22
    cols = [("fit_s", "Fit time", 1.7), ("proc_s", "Start to finish", 4.13), ("combined_mib", "Host RAM and GPU memory", 6.56)]
    ratio = {}
    for j, (f, title, x0) in enumerate(cols):
        ax = pg.axes(x + x0, y + 0.9 * unit, aw, h - 0.9 * unit)
        ax.set_xscale("log"); ax.set_xlim(0.9, 5); ax.set_ylim(h / unit, 0.9); bare_y(ax)
        ax.axvspan(0.9, 1, color=ZONE, lw=0, zorder=0); ax.axvline(1, color=BAD, lw=0.9, zorder=1)
        log_ticks(ax.xaxis, [1, 2, 4], lambda v: f"{v:g}\u00d7"); ax.set_xlabel("times faster (log scale)" if j < 2 else "times less (log scale)", labelpad=2)
        c1, c2 = x0 + aw + 0.46, x0 + aw + 0.95
        T.ax.text((x0 + c2) / 2, 0.86 * unit - 0.2, title, ha="center", va="baseline", fontsize=FS_SMALL, fontweight="bold", color=MUTED)
        T.ax.plot([x0, c2], [0.86 * unit - 0.14] * 2, color=RULE, lw=0.8)
        T.head(c1, 0.86 * unit + 0.02, NAME["mid"], ha="right", color=MID_TXT); T.head(c2, 0.86 * unit + 0.02, NAME["old"], ha="right", color=OLD_TXT)
        for pp, name, near, far in slots:
            if near is None:
                continue
            for c, run, base, color in ((c1, near, "v280", "mid"), (c2, far, "v260", "old")):
                yy = (pp + 0.5) * unit - ROW_H / 2
                if f not in run[base]:
                    T.label(c, yy, "\u2013", color=MUTED); continue
                a, b = run[base][f], run["v290"][f]
                ratio[f, color, len(ratio)] = a / b
                MARK[color](ax, a / b, pp + 0.5, s=40)
                T.label(c, yy, times(a, b), color=verdict(a, b, 0.005), fontweight="bold" if verdict(a, b, 0.005) != INK else "normal", fontsize=FS_SMALL)
    for pp, name, near, far in slots:
        yy = (pp + 0.5) * unit - ROW_H / 2
        if near is None:
            T.label(0, yy, name, ha="left", fontsize=FS_SMALL, fontweight="bold", color=MUTED)
        else:
            T.label(lab, yy, name)
    get = lambda f, c: [v for (g, d, _), v in ratio.items() if (g, d) == (f, c)]
    n = len(get("fit_s", "mid"))
    faster = [sum(v > 1 for v in get("fit_s", c)) for c in ("mid", "old")]
    l40 = [(a, b) for _, a, b in groups[1][1]]
    assert n == 8 and faster == [7, 7] and min(get("combined_mib", "old")) > 1 and min(get("fit_s", "mid") + get("fit_s", "old")) > 0.96
    assert all(a["v290"]["proc_s"] < a["v280"]["proc_s"] and b["v290"]["proc_s"] < b["v260"]["proc_s"] for a, b in l40)
    save = [(b["v260"]["combined_mib"] - b["v290"]["combined_mib"]) / GiB for _, g in groups for _, _, b in g]
    near_mem = [(a["v290"]["combined_mib"] - a["v280"]["combined_mib"]) / GiB for _, g in groups for _, a, _ in g]
    pg.title(x, y - 0.88, "C", f"Of {n} GPU workloads, {faster[0]} fit faster than in {NAME['mid']} and {faster[1]} faster than in {NAME['old']}; all need less memory than in {NAME['old']}",
             f"How many times faster or lighter {NAME['new']} is than each earlier version run next to it, one run each; left of the red line is worse. It needs {min(save):.1f} to {max(save):.1f} GiB less",
             f"than {NAME['old']}; against {NAME['mid']} memory falls or grows by at most {max(near_mem):.2f} GiB. On the L40S, all {len(l40)} runs finish sooner than in either version. The L40S runs",
             f"next to {NAME['old']} used a pre-release build.")
    return y + h


def first_ints(text):
    return tuple(int(v) for v in text.split("=")[-1 if text.startswith("flips") else 0].split(" ")[0].split("/"))


def core_nulls(R):
    """Rows by kind of test: label, what was tested in one run, false calls in both versions (the worst format, size, draw or order)."""
    tests = [("Sequencing depth", [
                 ("Depth rises 10-fold across cells", ["c1_depth_ramp_10x_raw", "c1_depth_ramp_10x_norm_log1p", "c1_depth_ramp_10x_binary_01"]),
                 ("Half the cells at one-third depth", ["c1_thinning_5050_3x_raw", "c1_thinning_5050_3x_norm_log1p", "c1_thinning_5050_3x_binary_01"]),
                 ("Every cell at equal depth", ["c1_equal_depth_simplex_raw", "c1_equal_depth_simplex_norm_log1p"]),
                 ("Real Norman depths, 3 draws", ["c1_norman_full11855_dp_raw"])]),
             ("Data with no links", [
                 ("4,000 to 20,000 cells", ["c5_ladder_nb_4000x2000", "c5_ladder_nb_10000x2500", "c5_ladder_nb_20000x2500"]),
                 ("36,601 genes", ["c5_wide_36601_counts"])]),
             ("Swapped roles", [("Sham perturbation, both orders", ["c4_role_swap_null"])])]
    new, mid = R.d["null_guards"], R.mid["null_guards_17_of_17_and_cpu_parity"]
    out, used = [], set()
    for kind, group in tests:
        rows = []
        for name, keys in group:
            got, before = [], []
            for k in keys:
                got += [first_ints(t) for t in (new[k].values() if isinstance(new[k], dict) else [new[k]])]
                v = mid[k]
                if isinstance(v, dict) and "fp" in v:
                    assert v["tested"] == got[-1][1]
                    before += [v["fp"], *v.get("seeds", [])]
                else:
                    before += list(v.values()) if isinstance(v, dict) else [v]
            size = {g[1] for g in got}
            assert len(size) == 1 or kind == "Data with no links", name
            used |= set(keys)
            rows.append((name, f"{max(size)} regulators" if "Sham" in name else nice(max(size)), {"mid": max(before), "new": max(g[0] for g in got)}))
        out.append((kind, rows))
    p, s = R.pair, R.sep
    gpu = [p["matched_l4_scale"][k] for k in ("1m", "wide_5k_36601")] + [p["matched_l40s_runs"][k] for k in ("1m", "wide_5k_36601")]
    cpu = list(p["matched_16vcpu_spot_cpu"].values())
    more = [s["l4_scale"][k] for k in ("1m", "wide_5k_36601")] + [s["l40s"][k] for k in ("1m", "wide_5k_36601")] + [s["cpu_16vcpu"][k] for k in ("synth_10k", "synth_150k")]
    assert not any(v["v290"]["calls"] for v in more)
    for name, runs in (("Panel C, 1M cells or 36,601 genes", gpu), ("Panel A, on a CPU", cpu)):
        out[1][1].append((name, f"{len(runs)} runs", {r: max(v[TAG[r]]["calls"] for v in runs) for r in PAIR}))
    assert len(set(new) - used) == 3 and R.d["null_guards_17_of_17_fp"] == 0
    return out


def fig2_core(pg, R, x, y, w):
    """D: false calls where no links exist, calls that change on a rerun, and the shrinkage weight that is computed."""
    lab, cw = 2.36, 0.5
    kinds = core_nulls(R)
    new, mid = R.d["null_guards"], R.mid["null_guards_17_of_17_and_cpu_parity"]
    again = ["c2_row_shuffle_papalexi", "c2_col_shuffle_papalexi", "c3_5seed_papalexi"]
    assert all(new[k].startswith("flips=0/") and mid[k]["flips"] == 0 for k in again[:2])
    assert new[again[2]].startswith("calls=[0, 0, 0, 0, 0]") and mid[again[2]]["calls"] == [0] * 5
    s5 = {"mid": mid["dream5_net1_stability"], "new": R.d["dream5_net1_stability"]}
    seeds = {"mid": s5["mid"]["seeds5_calls"], "new": s5["new"]["seeds5"]}
    parity = {"mid": R.mid["cpu_vs_native_cuda_fp64_parity_13_of_13"]["per_dataset"], "new": R.d["cpu_vs_native_cuda_parity_spot6"]}
    flips = [("DREAM5 net 1, reordered", {r: v["row_col_shuffle_flips"] for r, v in s5.items()}, ""),
             ("Papalexi, reordered or 5 seeds", {r: 0 for r in PAIR}, nice(int(new[again[0]].split("/")[1].split(" ")[0]))),
             ("On a CPU or on a GPU", {r: sum(v["flips"] for v in q.values()) for r, q in parity.items()}, f"{len(parity['mid'])} and {len(parity['new'])} sets")]
    n_rows = sum(len(rows) for _, rows in kinds)
    sec = 0.2
    y2 = len(kinds) * sec + n_rows * ROW_H + 0.3
    y3 = y2 + (len(flips) + 1) * ROW_H + 0.64
    T = Table(pg, x, y, w, y3 + 5 * ROW_H)
    cx = {"mid": lab, "new": lab + cw}
    for run, c in cx.items():
        T.version(c + cw / 2, sec, run)
    T.head(w, sec, "Links tested", ha="right")
    yy = 0
    for kind, rows in kinds:
        T.section(yy + sec - 0.05, kind); yy += sec
        for name, size, out in rows:
            T.label(lab - 0.08, yy, name)
            for run, c in cx.items():
                T.false(c, yy, cw, out[run])
            T.label(w, yy, size, fontsize=FS_SMALL, color=MUTED)
            yy += ROW_H
    T.section(y2 - 0.07, "Calls that change when the same data are run again")
    for i, (name, vals, size) in enumerate(flips):
        T.label(lab - 0.08, y2 + i * ROW_H, name)
        for run, c in cx.items():
            T.false(c, y2 + i * ROW_H, cw, vals[run])
        T.label(w, y2 + i * ROW_H, size, fontsize=FS_SMALL, color=MUTED)
    T.label(lab - 0.08, y2 + len(flips) * ROW_H, "DREAM5 net 1, calls in each of 5 seeds", color=MUTED, fontsize=FS_SMALL)
    for run, c in cx.items():
        assert len(set(seeds[run])) == 1 and seeds[run][0] > 0 and len(seeds[run]) == 5
        T.label(c + cw / 2, y2 + len(flips) * ROW_H, nice(seeds[run][0]), ha="center", fontsize=7.6, color=MUTED)
    assert not any(v for _, rows in kinds for r in rows for v in r[2].values()) and not any(v for f in flips for v in f[1].values())

    k0, hard = R.d["minimax_k0_sweep_5seed"], R.mid["minimax_k0_sweep"]
    by, c3 = [k0[k] for k in ("0.5x", "1.0x", "2.0x")], (w - lab) / 3
    assert k0["n_planted"] == hard["two_parent_n_true"] == 100 and hard["open_hand_set_sensitive_constants"] == 0
    T.section(y3 - 0.24, "Shrinkage weight: computed from the data size, not set")
    for j, (v, u, text) in enumerate(zip(by, (hard["multipliers"][k] for k in ("0.5", "1.0", "2.0")), ("Half", "As computed", "Twice"))):
        T.head(lab + (j + 0.5) * c3, y3, text, fontsize=7.4)
        T.false(lab + j * c3, y3, c3, v["hub_fp_tot"] + v["fp_raw_tot"] + v["fp_log_tot"])
        for i, f in enumerate(("raw", "log")):
            found = v[f"tp_{f}_mean"]
            T.cell(lab + j * c3, y3 + (1 + i) * ROW_H, c3, f"{found:.1f}", "good" if found == k0["n_planted"] else "partly")
        for i, f in enumerate(("raw", "log1p")):
            T.cell(lab + j * c3, y3 + (3 + i) * ROW_H, c3, f"{u[f + '_tp_mean']:.1f}", "partly")
    for i, text in enumerate(("False calls, no links or planted links", f"Found of {k0['n_planted']} planted, raw counts", "\u2026 log counts", f"Harder set, {NAME['mid']} only, raw", "\u2026 log counts")):
        T.label(lab - 0.08, y3 + i * ROW_H, text)
    tests = R.d["tests_clean_no_torch"]
    assert not tests["failed"]
    for i, line in enumerate((f"No constant found sensitive in the {NAME['mid']} audit is set by hand. With PyTorch",
                              f"absent, all {tests['passed']} software tests pass ({tests['skipped_torch_interop']} more need PyTorch and are skipped).")):
        T.ax.text(0, T.h + 0.2 + 0.155 * i, line, va="baseline", fontsize=FS_SMALL, color=MUTED, clip_on=False)
    pg.title(x, y - 0.66, "D", "No false calls in the core null tests, no unstable calls",
             "Links called where none exist, the worst result of each row, on a GPU",
             "unless it says otherwise. Sham: regulators whose weights shift. Papalexi",
             f"makes no calls in its reruns; DREAM5 network 1 makes {nice(seeds['new'][0])} each time.")
    return y + T.h + 0.36


def fig2_signed(pg, R, x, y, w):
    """E: false calls on perturbation data transformed so that values can be negative, and planted links found."""
    new, old = R.d["signed_arm_depth"], R.mid["signed_arm_depth"]
    low, fresh, planted = new["low_L400"], new["unseen10"], new["planted_clr_5seeds"]
    assert low == old["low_L400"] and new["std_L2000_24_configs_total_fp"] == old["std_L2000_null_24configs_fp"]
    assert sum(fresh.values()) == old["unseen10_60configs_fp"] and planted == old["planted_clr_5seeds_tp_fp"] and not any(fp for _, fp in planted)
    kinds = [("clr", "clr", "CLR"), ("row_centered_lp", "row_centered", "Zero-mean"), ("per_cell_zscore_lp", "per_cell_zscore", "Cell z-score"), ("pearson", None, "Pearson")]
    depth = [("0.5", "0.5\u00d7"), ("2.0", "2\u00d7")]
    assert set(low) == {f"{k}_r{r}" for k, _, _ in kinds for r, _ in depth} and set(fresh) == {f"{k}_r{r}_total" for _, k, _ in kinds if k for r, _ in depth}
    lab = 1.72
    cw, y2 = (w - lab) / 4, 4 * ROW_H + 0.4
    T = Table(pg, x, y, w, y2 + ROW_H)
    for j, (key, short, name) in enumerate(kinds):
        T.head(lab + (j + 0.5) * cw, 0, name, fontsize=7.4)
        for i, (r, _) in enumerate(depth):
            T.false(lab + j * cw, i * ROW_H, cw, low[f"{key}_r{r}"])
        T.false(lab + j * cw, 3 * ROW_H, cw, sum(fresh[f"{short}_r{r}_total"] for r, _ in depth) if short else None)
    for i, (_, q) in enumerate(depth):
        T.label(lab - 0.08, i * ROW_H, f"400 UMI, {q} depth")
    T.label(lab - 0.08, 2 * ROW_H, "2,000 UMI, 24 tests"); T.false(lab, 2 * ROW_H, 4 * cw, new["std_L2000_24_configs_total_fp"])
    T.label(lab - 0.08, 3 * ROW_H, "\u2026 ten new seeds, 60 tests")
    c2 = (w - lab) / len(planted)
    T.label(lab - 0.08, y2, f"CLR links found of {R.planted}")
    for j, (tp, _) in enumerate(planted):
        T.head(lab + (j + 0.5) * c2, y2, f"seed {j + 1}", fontsize=7.4)
        T.cell(lab + j * c2, y2, c2, str(tp), "good" if tp == R.planted else "partly")
    clr, hits, n = [low[f"clr_r{r}"] for r, _ in depth], sum(tp for tp, _ in planted), R.planted * len(planted)
    assert min(clr) > 100 and not any(v for k, v in low.items() if not k.startswith("clr"))
    pg.title(x, y - 0.82, "E", "Signed perturbation data: CLR still fails at 400 UMI per cell",
             "Top: false calls with no true effects, one group having less or more depth.",
             f"Bottom: planted links found at 2,000 UMI, {hits} of {n} with none false.",
             f"All counts match {NAME['mid']}. \u2013: not tested.")
    return y + T.h


def fig2_mask(pg, R, x, y, w):
    """F: weights of targets without a mask that change when other targets are masked."""
    d = R.pair["prior_mask_leak"]
    t, g, k, n = d["n_regulators"], d["n_genes"], d["n_masked_targets"], d["n_unmasked_weights"]
    assert (g - k) * t == n
    lab, step = 0.62, 0.68
    gw = w - lab
    gh = gw * t / g  # to scale
    out = {r: (d[TAG[r]]["n_mutated_weights_gt_1e12"], d[TAG[r]]["max_unmasked_dw"]) for r in PAIR}
    a, b = t / g, (t + k) / g  # the masked targets come right after the regulators
    ax = pg.canvas(x, y, w, step + gh)
    for i, r in enumerate(PAIR):
        y0 = i * step
        hit, most = out[r]
        fill, tone = (BAD, "white") if hit else (CLEAR, NEW)
        ax.text(lab - 0.08, y0 + gh / 2, NAME[r], ha="right", va="center_baseline", fontsize=FS, fontweight="bold", color=TONE[r])
        for u, v in ((0, a), (b, 1)):
            ax.add_patch(Rectangle((lab + u * gw, y0), (v - u) * gw, gh, fc=fill, ec="none"))
        ax.add_patch(Rectangle((lab + a * gw, y0), (b - a) * gw, gh, fc="#D9DCE3", ec=OLD, hatch="////", lw=0))
        text = f"{nice(hit)} of {nice(n)} change,\nby up to {most:.1f}" if hit else f"{hit} of {nice(n)} change"
        ax.text(lab + (b + 1) / 2 * gw, y0 + gh / 2, text, ha="center", va="center_baseline", fontsize=FS_SMALL, fontweight="bold", color=tone)
    ax.text(lab + (a + b) / 2 * gw, -0.05, "masked", ha="center", va="baseline", fontsize=7.4, color=MUTED)
    assert out["new"] == (0, 0.0) and out["mid"][0] > 0.99 * n
    slopes = d["v280"]["n_mutated_betas_gt_1e12"], d["v280"]["max_unmasked_db"]
    assert slopes[1] < 1e-11 and d["v290"]["n_mutated_betas_gt_1e12"] == 0
    pg.title(x, y - 0.82, "F", "Masking some targets now leaves the others untouched",
             f"Weights of {t} regulators (rows) on {g} targets (columns). A mask on {k}",
             f"targets should not move the rest. In {NAME['mid']}, {slopes[0]} fitted slopes also",
             "shift, but only by rounding (below 10$^{\\minus 11}$).")
    return y + step + gh


def fig2_hidden(pg, R, x, y, w):
    """G: links called because a hidden factor or shared programs move genes together, and large regulons missed."""
    old, new = R.mid["paired_hidden_factor_original_l4"], R.d["j6_hidden_factor"]
    rank = R.d["j8b_shared_programs"]
    assert old == new and rank == R.mid["shared_programs_k3_to_k24"]
    broad = new["broad_confounder_raw_cp10k_log1p_total_fp"] + new["gauss_1factor_3k_40k_20runs_total_fp"] + sum(new["binary_2state_counts"]) + sum(new["polish_a_G34_k14"])
    narrow = [("{2} of {0} genes".format(*(part[1:] for part in k.split("_"))), v) for k, v in new["narrow_factors"].items()]
    lab, cw, x1 = 1.2, 0.33, 2.36  # the last is where the right-hand strips start
    regulon = {int(k[1:]): v for k, v in new["dense_target_true_regulon"].items()}
    assert not any(v["fp"] for v in regulon.values())
    strips = [("Gaussian: genes driven, of 180", [(k[1:], v) for k, v in new["small_module_k_gauss"].items()]),
              ("Sparse: programs, gene share", [("{}, {}%".format(*k[1:].split("_f")), v) for k, v in new["sparse_programs"].items()]),
              ("Dense: programs, worst of 3", [(k[1:], max(v)) for k, v in rank.items()]),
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
    assert not broad and any(v["log1p"] for _, v in narrow)
    miss = min(n for n, v in regulon.items() if v["tp"] < 0.1 * n)
    assert all(v["tp"] == n for n, v in regulon.items() if n < miss) and all(v["tp"] < 0.1 * n for n, v in regulon.items() if n >= miss)
    worst = max(v["log1p"] for _, v in narrow)
    pg.title(x, y - 0.82, "G", f"Narrow hidden factors still cause false calls, as in {NAME['mid']}",
             f"Left: one hidden factor drives a regulator and the genes listed (up to {worst}",
             "false calls). Bottom right: nearly all links are missed when one regulator",
             f"has {miss} targets or more. Every count is the same as in {NAME['mid']}.")
    return y + T.h


def fig2_norman(pg, R, x, y, w, unit=0.225):
    """H: predicting held-out double perturbations on Norman 2019, same data and split for both versions."""
    d = R.pair["norman2019_parity"]
    mid, new, add = d["v280"], d["v290"], dict(zip(("all_r", "top20_r"), d["v290"]["sum_of_singles"]))
    rows = [("Controls only", "ctrl_only"), ("With single perturbations", "ctrl_singles_nofdr"),
            ("\u2026 with error control", "ctrl_singles_fdr"), ("\u2026 on raw counts", "raw")]
    assert set(mid) == set(new) == {k for _, k in rows} | {"sum_of_singles"} and all(mid[k][:-1] == new[k][:-1] for _, k in rows) and mid["sum_of_singles"] == new["sum_of_singles"]
    lab, aw, gap, cs = 1.5, 0.86, 0.14, w - 0.39
    h = len(rows) * unit
    T = Table(pg, x, y, w, h)
    at = lambda i: (i + 0.5) * unit - ROW_H / 2
    for i, (name, k) in enumerate(rows):
        T.label(lab - 0.08, at(i), name, fontsize=FS_SMALL)
        T.change(cs, at(i), mid[k][-1], new[k][-1], lambda v: fixed(v, 1), MID_TXT)
    assert all(new[k][-1] < mid[k][-1] for _, k in rows)
    T.head(cs, 0, "Time (s)")
    for j, (f, name) in enumerate((("all_r", "All genes"), ("top20_r", "Top 20 genes"))):
        ax = pg.axes(x + lab + j * (aw + gap), y, aw, h)
        ax.set_xlim(0, 1); ax.set_ylim(len(rows), 0); bare_y(ax)
        ax.axvline(add[f], color=INC, lw=2.0, zorder=3)
        ax.text(1, -0.24, f"{name}", transform=ax.get_yaxis_transform(), ha="right", va="baseline", fontsize=FS_SMALL, color=MUTED)
        for i, (_, k) in enumerate(rows):
            v = new[k][j]
            assert v < add[f]
            m_mid(ax, v, i + 0.5); m_new(ax, v, i + 0.5)
            side = -1 if v > 0.5 else 1
            ax.annotate(fixed(v, 3), (v, i + 0.5), (6 * side, 0), textcoords="offset points", ha="right" if side < 0 else "left", va="center_baseline", fontsize=7.4, color=NEW, fontweight="bold")
        ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "0.5", "1"])
    pg.text(x + lab + aw + gap / 2, y + h + 0.32, "Correlation", ha="center", fontsize=FS)
    best = {f: max(new[k][j] for _, k in rows) for j, f in enumerate(add)}
    assert all(add[f] - best[f] > 0.04 for f in add)
    pg.title(x, y - 0.98, "H", "Norman 2019: adding two singles still predicts better",
             f"Predicted against measured change over {d['n_doubles']} held-out doubles, for",
             f"all {nice(d['n_genes'])} genes or the 20 that change most. Orange: adding the two",
             f"measured singles, {fixed(add['all_r'], 3)} and {fixed(add['top20_r'], 3)}. Both versions score the same",
             f"and make {nice(new['ctrl_singles_fdr'][2])} calls with error control.")
    return y + h


def cell_key(pg, x, y):
    """What the three cell colors of the tables below mean."""
    r = pg.fig.canvas.get_renderer()
    x = pg.text(x, y, "Cells in panels D, E and G:", fontsize=FS_SMALL, color=MUTED).get_window_extent(r).x1 / pg.fig.dpi + 0.14
    for fill, text in ((CLEAR, "no false calls, or every planted link found"), (PINK, "some planted links missed"), (BAD, "false calls, or no planted link found")):
        ax = pg.axes(x, y - 0.115, 0.24, 0.15)
        ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis("off"); ax.add_patch(Rectangle((0, 0), 1, 1, fc=fill, ec="none"))
        x = pg.text(x + 0.3, y, text, fontsize=FS_SMALL, color=INK).get_window_extent(r).x1 / pg.fig.dpi + 0.22


def make_fig2(R):
    pg = Page(9.0, 20.75)
    x, wl = 0.14, 4.2
    xr = x + wl + 0.3
    wr = pg.w - xr - 0.14
    pg.text(x, 0.3, f"nomos {NAME['new']}: wide data are fast again; scaling and calibration", fontsize=13, fontweight="bold")
    pg.key(x + 0.01, 0.56, [(m_new, f"nomos {NAME['new']}", NEW), (m_mid, f"nomos {NAME['mid']}", MID_TXT), (m_old, f"nomos {NAME['old']}, on PyTorch", OLD_TXT)])
    w = pg.w - 2 * x
    a = fig2_cpu(pg, R, x, 1.86, w)
    b = fig2_wide(pg, R, x, a + 1.72, w)
    c = fig2_gpu(pg, R, x, b + 1.26, w)
    cell_key(pg, x, c + 0.74)
    top = c + 1.08
    d = fig2_core(pg, R, x, top + 0.66, wl)
    e = fig2_signed(pg, R, x, d + 1.24, wl)
    f = fig2_mask(pg, R, xr, top + 0.82, wr)
    g = fig2_hidden(pg, R, xr, f + 1.26, wr)
    h = fig2_norman(pg, R, xr, g + 1.4, wr)
    assert max(e, h + 0.4) < pg.h - 0.05, (a, b, c, d, e, f, g, h, pg.h)
    return pg.fig


# ---------------------------------------------------------------- main

FIGS = {"fig1_nomos_benchmark_plate": make_fig1, "fig2_nomos_scaling_calibration": make_fig2}


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for flag, version, what in (("--provenance", "290", "benchmark results JSON"), ("--previous", "280", "results JSON of the v2.8.0 release"),
                                ("--older", "260", "results JSON of the v2.6.0 release"), ("--oldest", "250", "results JSON of the v2.5.0 release")):
        ap.add_argument(flag, type=Path, default=here / f"figures_v{version}_provenance.json", help=f"{what} (default: figures_v{version}_provenance.json beside this script)")
    ap.add_argument("--out-dir", type=Path, default=here, help="where to write the plates (default: beside this script)")
    a = ap.parse_args()
    set_style()
    R = Results(a.provenance, a.previous, a.older, a.oldest)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for name, make in FIGS.items():
        fig = make(R)
        fig.savefig(a.out_dir / f"{name}.png", dpi=300)
        fig.savefig(a.out_dir / f"{name}.pdf", metadata={"CreationDate": None})
        plt.close(fig)
        print(f"wrote {name}.png and {name}.pdf")


if __name__ == "__main__":
    main()
