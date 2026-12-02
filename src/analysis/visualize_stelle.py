#!/usr/bin/env python
import os
import sys
from collections import defaultdict
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
from scipy.optimize import curve_fit
from matplotlib import gridspec
from matplotlib.lines import Line2D

root_dir = Path(os.path.dirname(os.path.abspath(__file__))).parent.parent
sys.path.insert(0, str(root_dir / 'src'))
from stelle.analysis_pipeline import AnalysisPipeline

plt.rcParams["text.usetex"] = True
plt.rc('font', **{'family': 'serif', 'serif': ['Times']})

# ---------------------------------------------------------------- constants
diam = 15
dt = 1e-4
ttot = dt*2e9
tdec = 10*60
ndecorr = ttot/tdec
equil = 30

letters = ["a", "b", "c", "d"]
ms = ["s", "o", "^", "*"]
colors = ["r", "g", "b", "k"]
labs = ["no friction", "contact", "rolling"]
FRICTION = [(0, 0), (1, 0), (1, 1)]  # (contact, rolling) of the three friction panels
molwant = 1
rfwant = 10


# ---------------------------------------------------------------- generic helpers
def autocorr(x):
    corr = np.correlate(x, x, mode='full')
    result = corr[corr.size//2:]
    return result/result[0]

def sqr_root(x, x0):
    return x0 + .5 * x

def three_fourth_root(x, x0):
    return x0 + 3/4 * x

def cmapper(max, cm=mpl.cm.plasma, cmap_mod=1.2, min=0):
    norm = mpl.colors.Normalize(vmin=min, vmax=max*cmap_mod)
    cmap = mpl.cm.ScalarMappable(norm=norm, cmap=cm)
    cmap.set_array([])
    return cmap

def find(arr, val):
    """Index of val in arr (float tolerant)."""
    return np.argwhere(np.abs(arr - val) < 1e-8)[0][0]

def fric_index(d):
    """Friction panel (0 no friction, 1 contact, 2 rolling) of a run's details."""
    return 0 if d["contact"] == 0 else (1 if d["rolling"] == 0 else 2)

def make_axes(nplots):
    """Row of nplots square panels sharing the y axis."""
    fig = plt.figure(figsize=(5*nplots, 5))
    gs = gridspec.GridSpec(1, nplots, hspace=0, wspace=0)
    return fig, [fig.add_subplot(gs[:, i:i + 1]) for i in range(nplots)]

def style_axes(ax, xlabel, ylim=None, xlim=None, titles=labs, label_fs=30, tick_fs=30, letter=True, log=()):
    """Common panel formatting. log is True (all panels) or a collection of panel indices."""
    for i, a in enumerate(ax):
        if titles is not None:
            a.set_title(titles[i], fontsize=25)
        a.set_xlabel(xlabel, fontsize=label_fs)
        if letter:
            a.text(.05, .9, letters[i], fontsize=30, transform=a.transAxes)
        if ylim is not None:
            a.set_ylim(*ylim)
        if xlim is not None:
            a.set_xlim(*xlim)
        if log is True or (log and i in log):
            a.set_xscale("log")
            a.set_yscale("log")
        a.tick_params(axis='y', which='major', labelsize=tick_fs)
        a.tick_params(axis='x', which='major', labelsize=tick_fs)
        if i > 0:
            a.tick_params(which='both', left=False, labelleft=False)

def save(fig, name):
    fig.savefig(output_dir / name, bbox_inches="tight", dpi=300)


# ---------------------------------------------------------------- data loading
# rgs column -> key in pipeline.details
DETAIL_COLS = {
    "f": "functionality", "n": "n_beads", "rc": "r_core", "mols": "n_mol", "seed": "seed_start",
    "r_bond": "r_bond", "r_cbond": "r_cbond", "peclet": "peclet", "r_conf": "r_conf", "r_int": "r_int",
    "Dt": "Dt", "Dr": "Dr", "gamma": "gamma", "contact": "contact", "roll": "rolling", "brownian": "brownian",
    "d_pass": "d_pass", "r_pass": "r_pass", "Dt_pass": "Dt_pass", "gam_pass": "gam_pass",
    "kn_pass": "kn_pass", "en_pass": "en_pass", "kt_pass": "kt_pass", "et_pass": "et_pass",
    "mu_pass": "mu_pass", "kr_pass": "kr_pass", "er_pass": "er_pass", "mr_pass": "mr_pass",
    "core_pe": "core_pe", "cap_pe": "cap_pe", "epsattr": "epsattr", "rcutattr": "rcutattr",
    "epsattra": "epsattra", "rcutattra": "rcutattra",
}
INT_COLS = ["f", "n", "mols", "contact", "roll", "brownian"]
LENGTH_COLS = ["rc", "r_bond", "r_cbond", "r_conf", "r_int"]  # converted to mm

# (file glob, reader, {data key: file column})
SOURCES = [
    ('*static_properties.pqt', pd.read_parquet, {"static": "gyration", "asph": "asphericity", "armete": "arm_ete",
                                                 "rad": "rad_density", "form": "form_factor"}),
    ('*binning.csv', pd.read_csv, {"bin": "rad_density"}),
    ('*dynamical_properties.csv', pd.read_csv, {"time": "time", "msd": "msd_tot", "msd_std": "msd_tot_std",
                                                "msdc": "msd_core", "msdc_std": "msd_core_std",
                                                "rmsd": "angle_msd_core", "rmsd_std": "angle_msd_core_std"}),
    ('*interaction_properties.csv', pd.read_csv, {"itr_step": "timestep", "vctc": "contact_ratio",
                                                  "clrt": "close_ratio", "chull": "hull_intersection",
                                                  "wrap": "wrap_angle"}),
    ('*capture_properties.csv', pd.read_csv, {"hcr": "hull_cap_rat"}),
    # Full core distances/forces (several GB in total), only needed by cdists_*_fig and effpot_calc
    #('*cdf_properties.pqt', pd.read_parquet, {"cdists": "dist", "cforces": "force"}),
]

input_dir = root_dir / 'data/02_processed/stelle'
output_dir = root_dir / ('data/03_analyzed/stelle')
output_dir.mkdir(parents=True, exist_ok=True)

DETAILS = {}             # sim name -> pipeline.details
rows = []                # one entry per static file, becomes rgs
raw = defaultdict(dict)  # data key -> {sim name: series}
for sim in sorted(input_dir.glob('*')):
    if sim.name in ("old", ".DS_Store", "passives_old.zip"):
        continue
    details = AnalysisPipeline("mar_" + sim.name).details
    if details["r_int"] > 0:
        continue
    DETAILS[sim.name] = details
    if not list(sim.glob('*static_properties.pqt')):
        print(f'---Missing static data in {sim}.')
    for pattern, reader, cols in SOURCES:
        for file in sim.glob(pattern):
            table = reader(file)
            for key, col in cols.items():
                if col in table:  # newer quantities may be missing in older files
                    raw[key][sim.name] = table[col]
            if pattern == SOURCES[0][0]:  # one rgs row per static file
                rows.append({"sim": sim.name, **{c: details[k] for c, k in DETAIL_COLS.items()}})
    # Closest core-core distance at each interaction frame (over all pairs of stars)
    cdf_files = list(sim.glob('*cdf_properties.pqt'))
    if details["n_mol"] > 1 and cdf_files and sim.name in raw["itr_step"]:
        dist = pd.read_parquet(cdf_files[0], columns=["dist"])["dist"]
        raw["core_dist"][sim.name] = pd.Series(dist.groupby(level="timestep").min()
                                               .reindex(raw["itr_step"][sim.name]).values)

def frame(key, scale=1):
    if not raw[key]:
        return pd.DataFrame()
    return pd.concat([pd.Series(data, name=name) for name, data in raw[key].items()], axis=1) * scale

all_static = frame("static")
all_asphericity = frame("asph")
all_armete = frame("armete")
all_vctc = frame("vctc")
all_clrt = frame("clrt")
all_chull = frame("chull")
all_wrap = frame("wrap", 180/np.pi)  # degrees
all_rad = frame("rad")
all_form = frame("form")
all_bin = frame("bin", diam)
all_time = frame("time")
all_msd = frame("msd", diam**2)
all_msd_std = frame("msd_std", diam**2)
all_msdc = frame("msdc", diam**2)
all_msdc_std = frame("msdc_std", diam**2)
all_rmsd = frame("rmsd")
all_rmsd_std = frame("rmsd_std")
all_hcr = frame("hcr")
all_core_dist = frame("core_dist")  # simulation units (bead diameters)
#all_cdists = frame("cdists", diam)
#all_cforces = frame("cforces", diam)

rgs = pd.DataFrame(rows)
for c in DETAIL_COLS:
    rgs[c] = rgs[c].astype(float)
rgs[INT_COLS] = rgs[INT_COLS].astype(int)
rgs[LENGTH_COLS] *= diam
rgs["Dt"] = rgs["Dt"]*diam*diam

def add_stats(name, data, scale=1, keep=None):
    """Time average (after equilibration) and error of each run, aligned to rgs by sim name.
    keep: boolean frame, average only over the frames where it is True; the number of
    decorrelated samples is reduced by the fraction of frames kept."""
    data = data.iloc[equil:, :]
    nsamples = ndecorr
    if keep is not None:
        keep = keep.reindex(index=data.index, columns=data.columns, fill_value=False).astype(bool)
        data = data.where(keep)
        nsamples = ndecorr*keep.mean()
    rgs[f"{name}_mean"] = data.mean().reindex(rgs.sim).values*scale
    rgs[f"{name}_std"] = (data.std()*scale/np.sqrt(nsamples)).reindex(rgs.sim).values

add_stats("rg", all_static, diam)
# pair quantities
add_stats("v_ctc", all_vctc)
add_stats("clrt", all_clrt)
add_stats("chull", all_chull)
add_stats("wrap", all_wrap)
# "close" pair quantities: averages only over frames where the closest pair of cores
# is nearer than core_dist_max (simulation units)
core_dist_min = 5
core_dist_max = 7
close = (all_core_dist < core_dist_max) & (all_core_dist > core_dist_min)
add_stats("v_ctc_cl", all_vctc, keep=close)
add_stats("clrt_cl", all_clrt, keep=close)
add_stats("chull_cl", all_chull, keep=close)
add_stats("wrap_cl", all_wrap, keep=close)
add_stats("hcr", all_hcr)
add_stats("asph", all_asphericity)
add_stats("armete", all_armete, diam)
rgs["rg_mean_off"] = rgs["rg_mean"] - rgs["rc"]


# ---------------------------------------------------------------- selection helpers
def base_mask(ri, rf, nmol, pe, dpass):
    return ((rgs.peclet == pe) & (rgs.brownian == 0) & (rgs.r_conf == rf*diam) & (rgs.r_int == ri*diam)
            & (rgs.mols == nmol) & (rgs.d_pass == dpass))

def friction_masks(eps0=True):
    """One mask per friction panel; eps0 keeps only runs without arm attraction."""
    masks = [(rgs.contact == ctc) & (rgs.roll == rll) for ctc, rll in FRICTION]
    return [m & (rgs.epsattra == 0) for m in masks] if eps0 else masks

def eps_masks(epsa=None):
    """Two rolling-only panels: epsattra == 0 and epsattra != 0 (or == epsa)."""
    rolling = (rgs.contact == 1) & (rgs.roll == 1)
    attr = (rgs.epsattra != 0) if epsa is None else np.isclose(rgs.epsattra, epsa)
    titles = [r"$\epsilon_a=0$", r"$\epsilon_a\neq0$" if epsa is None else rf"$\epsilon_a={epsa}$"]
    return [rolling & (rgs.epsattra == 0), rolling & attr], titles

def run_matches(d, ri, rf, nmol, pe, dpass, **extra):
    return (d["r_conf"] == rf and d["r_int"] == ri and d["n_mol"] == nmol and d["peclet"] == pe
            and d["d_pass"] == dpass and all(d[k] == v for k, v in extra.items()))


# ---------------------------------------------------------------- scalar observable vs n or f
def scalar_fig(qty, ylabel, ylim, x="f", series=None, cmap=None, masks=None, titles=labs, scale_nf=False,
               savetxt=None, skip_empty=False, after=None, log=(), ri=0, rf=10, nmol=1, pe=2.3, dpass=0):
    """Plot rgs[qty_mean] against x ("f" or "n"), one series per value of the other variable,
    one panel per mask (default: the three friction cases, without arm attraction for x="f").
    savetxt = (prefix, tag) also writes each series to rc/. Returns fig, ax."""
    col = "n" if x == "f" else "f"
    if series is None:
        series = np.unique(rgs[col])
    if cmap is None:
        cmap = cmapper(np.max(series), min=np.min(series))
    if masks is None:
        masks = friction_masks(eps0=(x == "f"))
    base = base_mask(ri, rf, nmol, pe, dpass)

    fig, ax = make_axes(len(masks))
    for i, mask in enumerate(masks):
        for val in series:
            sel = rgs[base & mask & (rgs[col] == val)]
            if skip_empty and len(sel) == 0:
                continue
            y = sel[f"{qty}_mean"].values
            if scale_nf:
                y = y*val*sel.f.values
            ax[i].errorbar(sel[x].values, y, yerr=sel[f"{qty}_std"].values, c=cmap.to_rgba(val), linestyle="",
                           marker="o", label=f"{val}")
            if savetxt is not None:
                np.savetxt(output_dir / f"rc//{savetxt[0]}_n{val}_m{nmol}_pe{pe}_{savetxt[1]}{i}.txt",
                           np.column_stack((sel.f.values, sel[f"{qty}_mean"].values, sel[f"{qty}_std"].values)))
            if after is not None:
                after(ax[i], sel, cmap.to_rgba(val))

    ax[0].set_ylabel(ylabel, fontsize=30)
    ax[0].legend(title=rf"${col}$", title_fontsize=25, fontsize=25)
    style_axes(ax, rf"${x}$", ylim, titles=titles, log=log)
    return fig, ax

def pair_series(nmax):
    """Odd n up to nmax, as used in the two-star plots."""
    return np.unique(rgs[(rgs.n <= nmax) & (rgs.n % 2 != 0)].n), cmapper(nmax, min=np.min(rgs.n))

def R_g_n_fig(ri=0, rf=10, nmol=1, pe=2.3, dpass=0):
    fmin = 8
    arr = np.array([20, 70]) if rf == 0 else np.array([fmin, 16])

    def fit(a, sel, color):
        fcond = sel.n.values > fmin
        if len(sel.n.values) > 0:
            param, pcov = curve_fit(three_fourth_root, np.log(sel.n.values)[fcond], np.log(sel.rg_mean.values)[fcond],
                                    sigma=np.log(sel.rg_std.values)[fcond] / sel.rg_mean.values[fcond])
            a.plot(arr, np.exp(three_fourth_root(np.log(arr), *param)), linestyle='--', c=color)

    fs = np.unique(rgs[rgs.r_conf == rf*diam].f)
    fig, ax = scalar_fig("rg", r"$R_g[mm]$", (30, 300) if rf == 0 else (30, 100), x="n", series=fs, after=fit,
                         log=(2,), ri=ri, rf=rf, nmol=nmol, pe=pe, dpass=dpass)
    ax[-1].text(.45 if pe == 0 else .55, .75, r"$\propto N^{3/4}$", fontsize=25, transform=ax[-1].transAxes)
    save(fig, f"R_g_n_pe{pe}_rf{rf}.png")

def R_g_f_fig(ri=0, rf=10, nmol=1, pe=2.3, dpass=0):
    ns = np.unique(rgs[rgs.r_conf == rf*diam].n)
    fig, ax = scalar_fig("rg", r"$R_g[mm]$", (0, 300) if rf == 0 else (0, 100), series=ns,
                         ri=ri, rf=rf, nmol=nmol, pe=pe, dpass=dpass)
    save(fig, f"R_g_f_pe{pe}_rf{rf}.png")

def arm_ete_n_fig(ri=0, rf=10, nmol=1, pe=2.3, dpass=0):
    fig, ax = scalar_fig("armete", r"$R_{ee}[mm]$", (0, 120), x="n", ri=ri, rf=rf, nmol=nmol, pe=pe, dpass=dpass)
    save(fig, f"arm_ete_n_pe{pe}.png")

def arm_ete_f_fig(ri=0, rf=10, nmol=1, pe=2.3, dpass=0):
    fig, ax = scalar_fig("armete", r"$R_{ee}[mm]$", (0, 120), titles=None, ri=ri, rf=rf, nmol=nmol, pe=pe, dpass=dpass)
    save(fig, f"arm_ete_f_pe{pe}.png")

def asph_f_fig(ri=0, rf=10, nmol=1, pe=2.3, dpass=0):
    fig, ax = scalar_fig("asph", r"$A$", (0, .2), ri=ri, rf=rf, nmol=nmol, pe=pe, dpass=dpass)
    save(fig, f"asph_f_pe{pe}.png")

# Two-star quantities: (rgs column, y label, y max, y max of _eps plots, file prefix, multiply by n*f)
PAIR_QTYS = {
    "vctc": ("v_ctc", r"$c_v$", 0.3, 0.3, "c_v", False),
    "vctc_cl": ("v_ctc_cl", r"$c_v$(cl)", 0.3, 0.3, "c_v_cl", False),
    "clrt": ("clrt", r"$NfA_c$", 0.3, 0.8, "r_c", True),
    "clrt_cl": ("clrt_cl", r"$NfA_c$(cl)", 0.5, 0.8, "r_c_cl", True),
    "chull": ("chull", r"$c_h$", 0.12, 0.15, "c_h", False),
    "chull_cl": ("chull_cl", r"$c_h$(cl)", 0.12, 0.15, "c_h_cl", False),
    "wrap": ("wrap", r"$\theta_w[^\circ]$", 360, 360, "wrap", False),
    "wrap_cl": ("wrap_cl", r"$\theta_w[^\circ]$(cl)", 360, 360, "wrap_cl", False),
}
# y label and y max of the plots against n
PAIR_N = {"vctc": (r"$c_v$", 0.3), "clrt": (r"$r_c$", 0.015), "chull": (r"$c_h$", 0.12),
          "wrap": (r"$\theta_w[^\circ]$", 360)}

def pair_n_fig(name, ri=0, rf=10, nmol=2, pe=2.3, dpass=0):
    qty, _, _, _, prefix, _ = PAIR_QTYS[name]
    ylabel, ymax = PAIR_N[name]
    fig, ax = scalar_fig(qty, ylabel, (0, ymax), x="n", ri=ri, rf=rf, nmol=nmol, pe=pe, dpass=dpass)
    save(fig, f"{prefix}_n_pe{pe}_m{nmol}.png")

def pair_f_fig(name, ri=0, rf=10, nmol=2, pe=2.3, dpass=0, nmax=15):
    """Two-star quantity vs f, three friction panels (epsattra == 0 only)."""
    qty, ylabel, ymax, _, prefix, scale_nf = PAIR_QTYS[name]
    series, cmap = pair_series(nmax)
    fig, ax = scalar_fig(qty, ylabel, (0, ymax), series=series, cmap=cmap, scale_nf=scale_nf,
                         savetxt=(f"rc{name[4:]}", "set") if scale_nf else None,
                         ri=ri, rf=rf, nmol=nmol, pe=pe, dpass=dpass)
    save(fig, f"{prefix}_f_pe{pe}_m{nmol}.png")

def pair_f_eps_fig(name, ri=0, rf=10, nmol=2, pe=2.3, dpass=0, nmax=15, epsa=None):
    """Two-star quantity vs f, rolling only: epsattra == 0 vs epsattra != 0 (or == epsa)."""
    qty, ylabel, _, ymax, prefix, scale_nf = PAIR_QTYS[name]
    series, cmap = pair_series(nmax)
    masks, titles = eps_masks(epsa)
    fig, ax = scalar_fig(qty, ylabel, (0, ymax), series=series, cmap=cmap, masks=masks, titles=titles,
                         scale_nf=scale_nf, savetxt=(f"rc{name[4:]}", "eps") if scale_nf else None, skip_empty=True,
                         ri=ri, rf=rf, nmol=nmol, pe=pe, dpass=dpass)
    save(fig, f"{prefix}_f_eps_pe{pe}_m{nmol}.png")

# Named shortcuts, same signatures as before
# per-frame data of the two-star quantities (name in PAIR_QTYS without "_cl")
PAIR_FRAMES = {"vctc": all_vctc, "clrt": all_clrt, "chull": all_chull, "wrap": all_wrap}

def pair_dist_fig(name, ri=0, rf=10, nmol=2, pe=2.3, dpass=0, f_list=(3, 6), n_list=(9, 11, 13), epsa=None,
                  bins=40, dmax=None, min_count=10):
    """Two-star quantity (multiplied by n*f where PAIR_QTYS says so) averaged in bins of the closest
    core-core distance, drawn as lines, rolling only:
    epsattra == 0 (left) vs epsattra != 0 or == epsa (right). Line style = f, colour = n.
    Frames of all the runs (seeds) with the same parameters are pooled; bins with fewer than
    min_count frames are not drawn. dmax: upper edge of the distance range in mm (default: data max)."""
    _, ylabel, _, _, prefix, scale_nf = PAIR_QTYS[name]
    data = PAIR_FRAMES[name]
    masks, titles = eps_masks(epsa)
    base = base_mask(ri, rf, nmol, pe, dpass)
    cmap = cmapper(np.max(n_list), min=np.min(rgs.n))
    styles = ["-", "--", ":", "-."]

    # pooled (distance [mm], quantity) of each (panel, f, n)
    pooled = {}
    for i, mask in enumerate(masks):
        for f in f_list:
            for n in n_list:
                sims = [s for s in rgs[base & mask & (rgs.f == f) & (rgs.n == n)].sim
                        if s in data and s in all_core_dist]
                if not sims:
                    continue
                d = np.concatenate([all_core_dist[s].iloc[equil:].values for s in sims])*diam
                c = np.concatenate([data[s].iloc[equil:].values for s in sims])*(n*f if scale_nf else 1)
                ok = np.isfinite(d) & np.isfinite(c)
                pooled[i, f, n] = d[ok], c[ok]
    if not pooled:
        print(f"pair_dist_fig({name}): no matching runs with core distances (needs the cdf data).")
        return
    if dmax is None:
        dmax = max(d.max() for d, _ in pooled.values())
    edges = np.linspace(0, dmax, bins + 1)
    centers = (edges[1:] + edges[:-1])/2

    fig, ax = make_axes(len(masks))
    for (i, f, n), (d, c) in pooled.items():
        counts, _ = np.histogram(d, bins=edges)
        sums, _ = np.histogram(d, bins=edges, weights=c)
        good = counts >= min_count
        ax[i].plot(centers[good], sums[good]/counts[good], c=cmap.to_rgba(n),
                   linestyle=styles[list(f_list).index(f) % len(styles)])

    # legends: colours for n, line styles for f
    ax[0].legend(handles=[Line2D([], [], c=cmap.to_rgba(n), label=f"{n}") for n in n_list],
                 title=r"$n$", title_fontsize=20, fontsize=20, loc="upper right")
    ax[-1].legend(handles=[Line2D([], [], c="k", linestyle=styles[j % len(styles)], label=f"{f}")
                           for j, f in enumerate(f_list)],
                  title=r"$f$", title_fontsize=20, fontsize=20, loc="upper right")
    ax[0].set_ylabel(ylabel, fontsize=30)
    ymax = max(a.get_ylim()[1] for a in ax)  # right panel has no y tick labels: same y range
    style_axes(ax, r"$d_{cc}[mm]$", ylim=(0, ymax), xlim=(0, dmax), titles=titles, tick_fs=25)
    save(fig, f"{prefix}_dist_pe{pe}_m{nmol}.png")
    return fig, ax

def vctc_dist_fig(**kw): return pair_dist_fig("vctc", **kw)
def clrt_dist_fig(**kw): return pair_dist_fig("clrt", **kw)
def chull_dist_fig(**kw): return pair_dist_fig("chull", **kw)
def wrap_dist_fig(**kw): return pair_dist_fig("wrap", **kw)

def vctc_n_fig(**kw): pair_n_fig("vctc", **kw)
def clrt_n_fig(**kw): pair_n_fig("clrt", **kw)
def chull_n_fig(**kw): pair_n_fig("chull", **kw)
def wrap_n_fig(**kw): pair_n_fig("wrap", **kw)
def vctc_f_fig(**kw): pair_f_fig("vctc", **kw)
def clrt_f_fig(**kw): pair_f_fig("clrt", **kw)
def chull_f_fig(**kw): pair_f_fig("chull", **kw)
def vctc_cl_f_fig(**kw): pair_f_fig("vctc_cl", **kw)
def clrt_cl_f_fig(**kw): pair_f_fig("clrt_cl", **kw)
def chull_cl_f_fig(**kw): pair_f_fig("chull_cl", **kw)
def vctc_f_eps_fig(**kw): pair_f_eps_fig("vctc", **kw)
def clrt_f_eps_fig(**kw): pair_f_eps_fig("clrt", **kw)
def chull_f_eps_fig(**kw): pair_f_eps_fig("chull", **kw)
def vctc_cl_f_eps_fig(**kw): pair_f_eps_fig("vctc_cl", **kw)
def clrt_cl_f_eps_fig(**kw): pair_f_eps_fig("clrt_cl", **kw)
def chull_cl_f_eps_fig(**kw): pair_f_eps_fig("chull_cl", **kw)
def wrap_f_fig(**kw): pair_f_fig("wrap", **kw)
def wrap_cl_f_fig(**kw): pair_f_fig("wrap_cl", **kw)
def wrap_f_eps_fig(**kw): pair_f_eps_fig("wrap", **kw)
def wrap_cl_f_eps_fig(**kw): pair_f_eps_fig("wrap_cl", **kw)


# ---------------------------------------------------------------- scalar observable vs n*f
def nf_fig(qty, ylabel, ylim, fname, panels, fit=None, log=False, ri=0, rf=10, nmol=1, pe=2.3, dpass=0):
    """All friction cases in one panel, against n*f; fit = (fit function, x min, x range) or None."""
    fig, ax = make_axes(1)
    base = base_mask(ri, rf, nmol, pe, dpass) & (rgs.epsattra == 0)
    for j in panels:
        ctc, rll = FRICTION[j]
        sel = rgs[base & (rgs.contact == ctc) & (rgs.roll == rll)]
        nf = sel.f.values*sel.n.values
        ax[0].errorbar(nf, sel[f"{qty}_mean"].values, yerr=sel[f"{qty}_std"].values, c=colors[j], linestyle="",
                       marker=ms[j], label=labs[j])
        if fit is not None:
            func, xmin, arr = fit
            fcond = nf > xmin
            param, pcov = curve_fit(func, np.log(nf)[fcond], np.log(sel[f"{qty}_mean"].values)[fcond],
                                    sigma=np.log(sel[f"{qty}_std"].values)[fcond] / sel[f"{qty}_mean"].values[fcond])
            ax[0].plot(arr, np.exp(func(np.log(arr), *param)), linestyle='--', c=colors[j])
    ax[0].set_ylabel(ylabel, fontsize=30)
    ax[0].legend(fontsize=25, frameon=False)
    style_axes(ax, r"$f\times n$", ylim, titles=None, log=log)
    save(fig, fname)

def R_g_nf_fig(ri=0, rf=10, nmol=1, pe=2.3, dpass=0):
    fmin = 15
    arr = np.linspace(40, 300) if rf == 0 else np.linspace(fmin, 90)
    nf_fig("rg", r"$R_g[mm]$", (30, 300) if rf == 0 else (30, 90), f"R_g_nf_pe{pe}_rf{rf}.png", panels=[2],
           fit=(sqr_root, fmin, arr), log=True, ri=ri, rf=rf, nmol=nmol, pe=pe, dpass=dpass)

def arm_ete_nf_fig(ri=0, rf=10, nmol=1, pe=2.3, dpass=0):
    nf_fig("armete", r"$R_{ee}[mm]$", (0, 120), f"arm_ete_nf_pe{pe}.png", panels=range(3),
           ri=ri, rf=rf, nmol=nmol, pe=pe, dpass=dpass)


# ---------------------------------------------------------------- per-run curves (profiles, MSDs, ...)
def curve_fig(curve, by, want, ylabel, xlabel, ylim, fname, xlim=None, log=False, label_fs=25,
              ri=0, rf=10, nmol=1, pe=2.3, dpass=0):
    """One curve per run with n (by="n") or f (by="f") equal to want, coloured by the other
    variable, in the three friction panels. curve(column, details) returns (x, y, yerr or None),
    or None to skip the run. Runs with arm attraction are excluded from the by="f" plots.
    fname may use {want}, {pe} and {nmol}. Returns the plotted curves per panel as lists of (label, y)."""
    other, key = ("f", "functionality") if by == "n" else ("n", "n_beads")
    extra = {"n_beads": want} if by == "n" else {"functionality": want, "epsattra": 0}
    cmap = cmapper(np.max(rgs[other]), min=np.min(rgs[other]))
    fig, ax = make_axes(3)
    curves = [[], [], []]
    for column in all_rad:
        d = DETAILS[column]
        if not run_matches(d, ri, rf, nmol, pe, dpass, **extra):
            continue
        data = curve(column, d)
        if data is None:
            continue
        x, y, yerr = data
        lab, i = d[key], fric_index(d)
        if yerr is None:
            ax[i].plot(x, y, label=lab, c=cmap.to_rgba(lab))
        else:
            ax[i].errorbar(x, y, yerr=yerr, label=lab, c=cmap.to_rgba(lab))
        curves[i].append((lab, y))

    ax[0].legend(title=rf"${other}$", title_fontsize=20, fontsize=20)
    ax[0].set_ylabel(ylabel, fontsize=label_fs)
    style_axes(ax, xlabel, ylim, xlim, label_fs=label_fs, tick_fs=25, letter=False, log=log)
    save(fig, fname.format(want=want, pe=pe, nmol=nmol))
    return curves

def rad_curve(column, d):
    bins = all_bin[column]
    dr = bins[1] - bins[0]
    return bins, all_rad[column].iloc[equil:].mean() / (2*np.pi*bins*dr)*diam**2*np.pi/4, None

def form_curve(column, d):
    try:
        form = all_form[column].iloc[equil:].mean()
        k_vals = np.logspace(-2, 3, num=len(form))/diam
    except Exception:
        return None
    return k_vals, form, None

def msd_curve(msd, msd_std):
    return lambda column, d: (all_time[column], msd[column], msd_std[column])

def cdists_curve(column, d):
    counts, bins = np.histogram(all_cdists[column], bins=40, range=(10, 250))
    bm = (bins[1:] + bins[:-1]) / 2
    bd = (bins[1:] - bins[:-1])
    return bm, counts / (2*np.pi*bm*bd*len(all_cdists[column]))*diam**2*np.pi/4, None

def rad_n_fig(n_want=5, **kw):
    curve_fig(rad_curve, "n", n_want, r"$\phi(r)A_p$", r"$r[mm]$", (0, 3.0), "rad_n{want:d}_pe{pe}.png", xlim=(0, 80), **kw)

def rad_f_fig(f_want=6, pe=2.3, **kw):
    curves = curve_fig(rad_curve, "f", f_want, r"$\phi(r)A_p$", r"$r[mm]$", (0, 3.0), "rad_f{want:d}_pe{pe}.png",
                       xlim=(0, 80), pe=pe, **kw)
    # Profiles as text: first row = n values, first column = r
    for suffix, panel in zip(["", "_contact", "_rolling"], curves):
        table = np.vstack([[0] + [lab for lab, _ in panel],
                           np.column_stack([all_bin.iloc[:, 0].values] + [y.values for _, y in panel])])
        np.savetxt(output_dir / f"plot_data/rad_f{f_want:d}_pe{pe}{suffix}.txt", table, delimiter=" ")

def form_n_fig(n_want=5, **kw):
    curve_fig(form_curve, "n", n_want, r"$S(q)/(N-1)$", r"$q[mm^{-1}]$", (5e-3, 1.1), "form_n{want:d}.png",
              log=True, label_fs=30, **kw)

def form_f_fig(f_want=6, **kw):
    curve_fig(form_curve, "f", f_want, r"$S(q)/(N-1)$", r"$q[mm^{-1}]$", (2e-3, 1.1), "form_f{want:d}_pe{pe}.png",
              log=True, label_fs=30, **kw)

MSD_KINDS = {  # name: (data, std, y label)
    "msd": (lambda: (all_msd, all_msd_std), r"$MSD[mm^2]$"),
    "msdc": (lambda: (all_msdc, all_msdc_std), r"$MSD[mm^2]$"),
    "rmsd": (lambda: (all_rmsd, all_rmsd_std), r"$RMSD[rad^2]$"),
}

def msd_fig(name, by, want, rf=10, **kw):
    data, ylabel = MSD_KINDS[name]
    if name == "rmsd":
        ylim = (1e-8, 1e5 if by == "n" else 1e8)
    else:
        ylim = (1e-6, 1e5 if rf > 0 else 1e8)
    curve_fig(msd_curve(*data()), by, want, ylabel, r"$t[s]$", ylim, f"{name}_{by}{{want:d}}_pe{{pe}}.png",
              log=True, rf=rf, **kw)

def msd_n_fig(n_want=5, **kw): msd_fig("msd", "n", n_want, **kw)
def msd_f_fig(f_want=6, **kw): msd_fig("msd", "f", f_want, **kw)
def msdc_n_fig(n_want=5, **kw): msd_fig("msdc", "n", n_want, **kw)
def msdc_f_fig(f_want=6, **kw): msd_fig("msdc", "f", f_want, **kw)
def rmsd_n_fig(n_want=5, **kw): msd_fig("rmsd", "n", n_want, **kw)
def rmsd_f_fig(f_want=6, **kw): msd_fig("rmsd", "f", f_want, **kw)

def cdists_n_fig(n_want=5, nmol=2, **kw):
    curve_fig(cdists_curve, "n", n_want, r"$g(r)A_p$", r"$r[mm]$", (0, 1.2e-3), "cdists_n{want:d}_pe{pe}_m{nmol}.png",
              xlim=(0, 250), nmol=nmol, **kw)

def cdists_f_fig(f_want=6, nmol=2, **kw):
    curve_fig(cdists_curve, "f", f_want, r"$g(r)A_p$", r"$r[mm]$", (0, 1.2e-3), "cdists_f{want:d}_pe{pe}_m{nmol}.png",
              xlim=(0, 250), nmol=nmol, **kw)


# ---------------------------------------------------------------- effective potential between two stars
def effpot_calc(nmol=2, pe=2.3, n_want=15, aut_thresh=.01):
    fs = np.sort(rgs.f.unique())
    ris = np.sort(rgs.r_int.unique()).astype(int)
    eff_force = np.ones((len(fs), len(ris), 3))*np.nan
    eff_force_std = np.ones((len(fs), len(ris), 3))*np.nan
    for column in all_cforces:
        d = DETAILS[column]
        if d["r_conf"] == 0 and d["n_mol"] == nmol and d["peclet"] == pe and d["d_pass"] == 0 and d["n_beads"] == n_want:
            m, k, i = find(fs, d["functionality"]), find(ris, int(d["r_int"]*diam)), fric_index(d)
            eff_force[m, k, i] = np.mean(all_cforces[column])
            corr_time = np.argmax(autocorr((all_cforces[column]-eff_force[m, k, i])[:10000]) < aut_thresh)
            eff_force_std[m, k, i] = np.std(all_cdists[column])/np.sqrt(len(all_cforces[column])/corr_time)

    tag = f"n{n_want}_pe{pe}_m{nmol}"
    np.savetxt(output_dir / f"effpots//effpot_ri_{tag}.txt", ris, fmt='%d')
    np.savetxt(output_dir / f"effpots//effpot_f_{tag}.txt", fs, fmt='%d')
    np.save(output_dir / f"effpots//effpot_vals_{tag}.npy", eff_force)
    np.save(output_dir / f"effpots//effpot_std_{tag}.npy", eff_force_std)

def effpot_fig(n_want=15, nmol=2, pe=2.3):
    tag = f"n{n_want}_pe{pe}_m{nmol}"
    fs = np.loadtxt(output_dir / f"effpots//effpot_f_{tag}.txt")
    ris = np.loadtxt(output_dir / f"effpots//effpot_ri_{tag}.txt")
    forces = np.load(output_dir / f"effpots//effpot_vals_{tag}.npy")
    forces_std = np.load(output_dir / f"effpots//effpot_std_{tag}.npy")

    cmap = cmapper(len(fs))
    fig, ax = make_axes(3)
    ax[0].set_ylabel(r"$F$", fontsize=25)
    for i in range(3):
        for j in range(len(fs)):
            ax[i].errorbar(ris, forces[j, :, i], yerr=forces_std[j, :, i], color=cmap.to_rgba(j), label=fs[j])
        ax[i].axhline(0, c="k", ls="--", lw=2)
    ax[0].legend(title=r"f", title_fontsize=20, fontsize=20)
    style_axes(ax, r"$r[mm]$", (-4e3, 7e3), label_fs=25, tick_fs=25, letter=False)
    save(fig, f"effpot_n{n_want:d}_pe{pe}_m{nmol}.png")


# ---------------------------------------------------------------- capture of passive particles
def hcr_table(nmol, rf, pe, eps0):
    """Mean hull capture ratio indexed by [n, f, d_pass, friction]; also saved to hcr/."""
    ns = np.sort(rgs.n.unique())
    fs = np.sort(rgs.f.unique())
    dpass = np.sort(rgs.d_pass.unique())
    hcr = np.ones((len(ns), len(fs), len(dpass), 3))*np.nan
    hcr_std = np.ones((len(ns), len(fs), len(dpass), 3))*np.nan
    for column in all_hcr:
        d = DETAILS[column]
        if (d["r_conf"] == rf and d["n_mol"] == nmol and d["peclet"] == pe and d["d_pass"] > 0 and d["epsattr"] == 0
                and (not eps0 or d["epsattra"] == 0)):
            idx = find(ns, d["n_beads"]), find(fs, d["functionality"]), find(dpass, d["d_pass"]), fric_index(d)
            hcr[idx] = np.mean(all_hcr[column])
            hcr_std[idx] = np.std(all_hcr[column])/np.sqrt(ndecorr)

    tag = f"pe{pe}_m{nmol}"
    np.savetxt(output_dir / f"hcr//hcr_dpass_{tag}.txt", dpass, fmt='%d')
    np.savetxt(output_dir / f"hcr//hcr_f_{tag}.txt", fs, fmt='%d')
    np.savetxt(output_dir / f"hcr//hcr_n_{tag}.txt", ns, fmt='%d')
    np.save(output_dir / f"hcr//hcr_vals_{tag}.npy", hcr)
    np.save(output_dir / f"hcr//hcr_std_{tag}.npy", hcr_std)
    return ns, fs, dpass, hcr, hcr_std

def _hcr_fig(dpass, curves, ncolors, legend_title, ylim, fname):
    """curves[i] = list of (color index, label, y, yerr) for friction panel i."""
    cmap = cmapper(ncolors)
    fig, ax = make_axes(3)
    ax[0].set_ylabel(r"hcr", fontsize=25)
    for i in range(3):
        for j, lab, y, yerr in curves[i]:
            if np.isnan(y).all():
                continue
            ax[i].errorbar(dpass, y, yerr=yerr, color=cmap.to_rgba(j), label=lab, linestyle="", marker="o")
    ax[0].legend(title=legend_title, title_fontsize=20, fontsize=20)
    style_axes(ax, r"$\phi$", ylim, label_fs=25, tick_fs=25, letter=False)
    save(fig, fname)

def hcr_n_fig(nmol=1, rf=10, pe=2.3, n_want=11):
    ns, fs, dpass, hcr, hcr_std = hcr_table(nmol, rf, pe, eps0=False)
    k = find(ns, n_want)
    curves = [[(j, fs[j], hcr[k, j, :, i], hcr_std[k, j, :, i]) for j in range(len(fs))] for i in range(3)]
    _hcr_fig(dpass, curves, len(fs), r"f", (0, 0.125), f"hcr_n{n_want}_pe{pe}_m{nmol}.png")

def hcr_f_fig(nmol=1, rf=10, pe=2.3, f_want=6):
    ns, fs, dpass, hcr, hcr_std = hcr_table(nmol, rf, pe, eps0=True)
    m = find(fs, f_want)
    curves = [[(j, ns[j], hcr[j, m, :, i], hcr_std[j, m, :, i]) for j in range(len(ns))] for i in range(3)]
    _hcr_fig(dpass, curves, len(fs), r"n", (0, 0.25), f"hcr_f{f_want}_pe{pe}_m{nmol}.png")

def hcr_var_fig(nmol=1, rf=10, pe=2.3):
    Ds = np.sort(rgs.Dt_pass.unique())
    gams = np.sort(rgs.gam_pass.unique())
    fs = np.array([3, 6])
    hcr = np.ones((len(Ds), len(gams), len(fs)))*np.nan
    hcr_std = np.ones((len(Ds), len(gams), len(fs)))*np.nan
    for column in all_hcr:
        d = DETAILS[column]
        if (d["r_conf"] == rf and d["n_mol"] == nmol and d["peclet"] == pe and np.abs(d["d_pass"] - 0.05) < 1e-8
                and d["rolling"] > 0 and d["functionality"] in fs):
            idx = find(Ds, d["Dt_pass"]), find(gams, d["gam_pass"]), find(fs, d["functionality"])
            hcr[idx] = np.mean(all_hcr[column])
            hcr_std[idx] = np.std(all_hcr[column])/np.sqrt(ndecorr)

    cmap = cmapper(np.max(Ds))
    fig, ax = make_axes(len(fs))
    ax[0].set_ylabel(r"hcr", fontsize=25)
    for i in range(len(fs)):
        for j in range(len(Ds)):
            ax[i].errorbar(gams, hcr[j, :, i], yerr=hcr_std[j, :, i], color=cmap.to_rgba(Ds[j]), label=Ds[j],
                           linestyle="", marker="o")
    ax[0].legend(title=r"Dt", title_fontsize=20, fontsize=20)
    style_axes(ax, r"$\gamma$", (0, 0.25), titles=[f"f={f}" for f in fs], label_fs=25, tick_fs=25, letter=False)
    save(fig, f"hcr_all_pe{pe}_m{nmol}.png")

def _grid(nrows, ncols):
    """nrows x ncols panels, returned as a flat row-major list."""
    fig = plt.figure(figsize=(5 * ncols, 5 * nrows))
    gs = gridspec.GridSpec(nrows, ncols, hspace=0, wspace=0)
    return fig, [fig.add_subplot(gs[j:j + 1, i:i + 1]) for j in range(nrows) for i in range(ncols)]

def _style_grid(ax, nrows, ncols, xlabel):
    for r in range(nrows):
        for c in range(ncols):
            a = ax[c + ncols * r]
            a.tick_params(axis='y', which='major', labelsize=25)
            a.tick_params(axis='x', which='major', labelsize=25)
            a.set_ylim(0, 0.25)
            if c > 0:
                a.tick_params(which='both', left=False, labelleft=False)
            if r < nrows - 1:
                a.tick_params(which='both', bottom=False, labelbottom=False)
            else:
                a.set_xlabel(xlabel, fontsize=25)

def hcr_ctc_fig(nmol=1, rf=10, pe=2.3, fwant=3):
    kns, ens, kts, ers, mus = (np.sort(rgs[c].unique())[1:] for c in ["kn_pass", "en_pass", "kt_pass", "er_pass", "mu_pass"])
    shape = (len(kns), len(ens), len(kts), len(ers), len(mus))
    hcr = np.ones(shape)*np.nan
    hcr_std = np.ones(shape)*np.nan
    for column in all_hcr:
        d = DETAILS[column]
        if (d["r_conf"] == rf and d["n_mol"] == nmol and d["peclet"] == pe and np.abs(d["d_pass"] - 0.05) < 1e-8
                and d["rolling"] > 0 and d["functionality"] == fwant and d["epsattr"] == 0):
            idx = (find(kns, d["kn_pass"]), find(ens, d["en_pass"]), find(kts, d["kt_pass"]),
                   find(ers, d["er_pass"]), find(mus, d["mu_pass"]))
            hcr[idx] = np.mean(all_hcr[column])
            hcr_std[idx] = np.std(all_hcr[column])/np.sqrt(ndecorr)

    ncols, nrows = len(kns), len(kts)
    cmap = cmapper(len(mus))
    figs = [_grid(nrows, ncols), _grid(nrows, ncols)]  # one figure per en_pass value
    figs[0][1][0].set_ylabel(r"hcr", fontsize=25)
    for e, (fig, ax) in enumerate(figs):
        for j in range(ncols):
            ax[j].set_title(f"kn={kns[j]}", fontsize=25)
            for l in range(nrows):
                for t in range(len(mus)):
                    ax[j + ncols*l].errorbar(ers, hcr[j, e, l, :, t], yerr=hcr_std[j, e, l, :, t], color=cmap.to_rgba(t),
                                             label=mus[t], linestyle="", marker="o")
        _style_grid(ax, nrows, ncols, r"$er$")
    figs[0][1][0].legend(title=r"$\mu$", title_fontsize=20, fontsize=20)
    for e, (fig, ax) in enumerate(figs):
        save(fig, f"hcr_ctc_f_{fwant}_en{ens[e]}_pe{pe}_m{nmol}.png")

def hcr_ctc_alt_fig(nmol=1, rf=10, pe=2.3):
    kns, kts, mus = (np.sort(rgs[c].unique())[1:] for c in ["kn_pass", "kt_pass", "mu_pass"])
    fs = np.array([3, 6])
    shape = (len(kns), len(fs), len(kts), len(mus))
    hcr = np.ones(shape)*np.nan
    hcr_std = np.ones(shape)*np.nan
    for column in all_hcr:
        d = DETAILS[column]
        if (d["r_conf"] == rf and d["n_mol"] == nmol and d["peclet"] == pe and np.abs(d["d_pass"] - 0.05) < 1e-8
                and d["rolling"] > 0 and d["functionality"] in fs):
            idx = find(kns, d["kn_pass"]), find(fs, d["functionality"]), find(kts, d["kt_pass"]), find(mus, d["mu_pass"])
            hcr[idx] = np.mean(all_hcr[column])
            hcr_std[idx] = np.std(all_hcr[column])/np.sqrt(ndecorr)

    ncols, nrows = len(kns), len(kts)
    cmap = cmapper(len(mus))
    fig, ax = _grid(nrows, ncols)
    ax[0].set_ylabel(r"hcr", fontsize=25)
    for j in range(ncols):
        ax[j].set_title(f"kn={kns[j]}", fontsize=25)
        for l in range(nrows):
            for t in range(len(mus)):
                ax[j + ncols*l].errorbar(fs, hcr[j, :, l, t], yerr=hcr_std[j, :, l, t], color=cmap.to_rgba(t),
                                         label=mus[t], linestyle="", marker="o")
    ax[0].legend(title=r"$\mu$", title_fontsize=20, fontsize=20)
    _style_grid(ax, nrows, ncols, r"$f$")
    save(fig, f"hcr_ctc_alt_pe{pe}_m{nmol}.png")

def hcr_ctc_en_fig(nmol=1, rf=10, pe=2.3):
    ens = np.sort(rgs.epsattr.unique())[1:]
    gps = np.sort(rgs.rcutattr.unique())[1:]
    fs = np.array([3])
    hcr = np.ones((len(ens), len(fs), len(gps)))*np.nan
    hcr_std = np.ones((len(ens), len(fs), len(gps)))*np.nan
    # Reference values without attraction (epsattr=0), one per functionality
    hcr_ref = np.ones(len(fs))*np.nan
    hcr_ref_std = np.ones(len(fs))*np.nan
    for column in all_hcr:
        d = DETAILS[column]
        if not (d["r_conf"] == rf and d["n_mol"] == nmol and d["peclet"] == pe and np.abs(d["d_pass"] - 0.07) < 1e-8
                and d["rolling"] > 0 and d["functionality"] in fs):
            continue
        j = find(fs, d["functionality"])
        if d["epsattr"] == 0:
            hcr_ref[j] = np.mean(all_hcr[column])
            hcr_ref_std[j] = np.std(all_hcr[column])/np.sqrt(ndecorr)
        else:
            i, l = find(ens, d["epsattr"]), find(gps, d["rcutattr"])
            hcr[i, j, l] = np.mean(all_hcr[column])
            hcr_std[i, j, l] = np.std(all_hcr[column])/np.sqrt(ndecorr)

    # Ratio to the epsattr=0 reference, with errors propagated in quadrature
    ref = hcr_ref[None, :, None]
    ref_std = hcr_ref_std[None, :, None]
    hcr_ratio = hcr / ref
    hcr_ratio_std = np.abs(hcr_ratio) * np.sqrt((hcr_std / hcr)**2 + (ref_std / ref)**2)
    if np.any(np.isnan(hcr_ref)):
        print(f"hcr_ctc_en_fig: missing epsattr=0 reference for f={fs[np.isnan(hcr_ref)]}")

    cmap = cmapper(len(gps))
    fig, ax = make_axes(len(fs))
    for j in range(len(fs)):
        ax[j].axhline(1, c="gray", ls="--", lw=1, zorder=0)
        for t in range(len(gps)):
            ax[j].errorbar(ens, hcr_ratio[:, j, t], yerr=hcr_ratio_std[:, j, t], color=cmap.to_rgba(t), label=gps[t],
                           linestyle="", marker="o")
    ax[0].legend(title=r"$r_{cut}$", title_fontsize=20, fontsize=20)
    ax[0].set_ylabel(r"$hcr/hcr_{\epsilon=0}$", fontsize=25)
    style_axes(ax, r"$\epsilon$", titles=[f"f={f}" for f in fs], label_fs=25, tick_fs=25, letter=False)
    for a in ax:
        a.set_xscale("log")
    save(fig, f"hcr_ctc_kn_pe{pe}_m{nmol}.png")


# ---------------------------------------------------------------- active cores
def msdc_crp_fig(n_want=11, ri=0, nmol=1, pe=2.3, dpass=0, f_list=(3, 6), rf_list=(0, 10.0)):
    # Collect the matching runs (only contact=1, rolling=1 exist for core activity)
    runs = []
    for column in all_rad:
        d = DETAILS[column]
        if (d["n_beads"] == n_want and d["r_int"] == ri and d["n_mol"] == nmol and d["peclet"] == pe
                and d["d_pass"] == dpass and d["contact"] == 1 and d["rolling"] == 1
                and d["functionality"] in f_list and d["r_conf"] in rf_list):
            runs.append((d["core_pe"]/d["peclet"], d["functionality"], d["r_conf"], column))

    # Colour by rank of core_pe, since values span orders of magnitude
    crps = sorted(set(r[0] for r in runs if r[0] > 0))
    cmap = cmapper(max(len(crps) - 1, 1))
    crp_color = {crp: cmap.to_rgba(i) for i, crp in enumerate(crps)}

    nrows, ncols = len(rf_list), len(f_list)

    def make_grid():
        fig = plt.figure(figsize=(5 * ncols, 5 * nrows))
        gs = gridspec.GridSpec(nrows, ncols, hspace=0, wspace=0)
        return fig, [[fig.add_subplot(gs[i, j]) for j in range(ncols)] for i in range(nrows)]

    fig, ax = make_grid()            # MSD
    fig_a, ax_a = make_grid()        # growth exponent alpha = dlog(MSD)/dlog(t)

    for crp, f, rf, column in sorted(runs):
        i, j = list(rf_list).index(rf), list(f_list).index(f)
        style = dict(label="0", c="k", ls="--", lw=2, zorder=100) if crp == 0 else dict(label=f"{crp:g}", c=crp_color[crp])
        t, msd = all_time[column].values, all_msdc[column].values
        ax[i][j].errorbar(t, msd, yerr=all_msdc_std[column], **style)
        # Local growth exponent: derivative of log(MSD) with respect to log(t)
        ok = np.isfinite(t) & np.isfinite(msd) & (t > 0) & (msd > 0)
        if ok.sum() > 2:
            logt = np.log(t[ok])
            ax_a[i][j].plot(t[ok], np.gradient(np.log(msd[ok]), logt), **style)

    def format_grid(ax, ylabel, ylim_fn, yscale):
        for i, rf in enumerate(rf_list):
            for j, f in enumerate(f_list):
                a = ax[i][j]
                a.text(0.05, 0.92, rf"$f={f}$, $r_{{conf}}={rf:g}$", transform=a.transAxes, fontsize=20, va="top")
                a.tick_params(axis='both', which='major', labelsize=25)
                a.set_ylim(*ylim_fn(rf))
                a.set_xscale("log")
                a.set_yscale(yscale)
                if j == 0:
                    a.set_ylabel(ylabel, fontsize=25)
                else:
                    a.tick_params(which='both', left=False, labelleft=False)
                if i == nrows - 1:
                    a.set_xlabel(r"$t[s]$", fontsize=25)
                else:
                    a.tick_params(which='both', bottom=False, labelbottom=False)

        # Legend gathered from all panels (the reference may not exist in every panel)
        handles = {}
        for row in ax:
            for a in row:
                for h, l in zip(*a.get_legend_handles_labels()):
                    handles.setdefault(l, h)
        labels = sorted(handles, key=float)
        ax[0][0].legend([handles[l] for l in labels], labels, title=r"$v_0^c/v_0$", title_fontsize=20, fontsize=16, loc="lower right")

    format_grid(ax, r"$MSD[mm^2]$", lambda rf: (1e-6, 1e5 if rf > 0 else 1e8), "log")
    format_grid(ax_a, r"$\alpha$", lambda rf: (-0.5, 2.5), "linear")
    for row in ax_a:
        for a in row:
            for y in (0, 1, 2):
                a.axhline(y, c="gray", ls=":", lw=1, zorder=0)

    save(fig, f"msdc_crp_n{n_want:d}_pe{pe}.png")
    save(fig_a, f"msdc_alpha_crp_n{n_want:d}_pe{pe}.png")

def R_g_crp_fig(n_want=11, ri=0, nmol=1, pe=2.3, dpass=0, f_list=(3, 6), rf_list=(0, 10.0)):
    # Only contact=1, rolling=1 runs exist for core activity
    nplots = len(rf_list)
    fig = plt.figure(figsize=(5*nplots, 5))
    gs = gridspec.GridSpec(1, nplots, hspace=0, wspace=0.05)
    ax = [fig.add_subplot(gs[0, i]) for i in range(nplots)]

    cmap = cmapper(max(f_list), min=min(f_list))
    for i, rf in enumerate(rf_list):
        for fval in f_list:
            sel = rgs[(rgs.peclet == pe) & (rgs.n == n_want) & (rgs.f == fval) & (rgs.contact == 1) & (rgs.roll == 1)
                      & (rgs.r_conf == rf*diam) & (rgs.r_int == ri*diam) & (rgs.mols == nmol) & (rgs.d_pass == dpass)]
            sel = sel.sort_values("core_pe")
            act = sel[sel.core_pe > 0]
            ax[i].errorbar(act.core_pe.values/act.peclet.values, act.rg_mean.values, yerr=act.rg_std.values, c=cmap.to_rgba(fval),
                           marker="o", label=f"{fval}")
            # Passive-core reference (core_pe=0) as a horizontal line, since x is logarithmic
            ref = sel[sel.core_pe == 0]
            if len(ref) > 0:
                ax[i].axhline(ref.rg_mean.values[0], c=cmap.to_rgba(fval), ls="--")

    ax[0].set_ylabel(r"$R_g[mm]$", fontsize=30)
    ax[0].legend(title=r"$f$", title_fontsize=25, fontsize=25)
    for i, rf in enumerate(rf_list):
        ax[i].text(.05, .9, letters[i], fontsize=30, transform=ax[i].transAxes)
        ax[i].set_title(rf"$r_{{conf}}={rf:g}$", fontsize=25)
        ax[i].set_xlabel(r"$v_0^c/v_0$", fontsize=30)
        ax[i].set_xscale("log")
        ax[i].tick_params(axis='both', which='major', labelsize=30)
    ax[-1].yaxis.tick_right()

    save(fig, f"R_g_crp_n{n_want}_pe{pe}.png")


# ---------------------------------------------------------------- text exports
def export_plot_data():
    """Tables of the main averaged observables, for external plotting."""
    cols = ["f", "n", "peclet", "contact", "roll"]
    single = (rgs.brownian == 0) & (rgs.r_int == 0) & (rgs.mols == 1)
    conf = rgs.r_conf == 10*diam
    exports = [
        ("R_g", single & conf & (rgs.d_pass == 0) & (rgs.n % 2 != 0), cols + ["rg_mean", "rg_std"]),
        ("asph", single & conf & (rgs.d_pass == 0) & (rgs.n % 2 != 0), cols + ["asph_mean", "asph_std"]),
        ("R_g_noconf", single & (rgs.r_conf == 0) & (rgs.d_pass == 0) & (rgs.n != 14), cols + ["rg_mean", "rg_std"]),
        ("r_c", (rgs.brownian == 0) & (rgs.r_int == 0) & (rgs.mols > 1) & conf & (rgs.d_pass == 0) & (rgs.n % 2 != 0),
         cols + ["mols", "clrt_mean", "clrt_std"]),
        ("hcr", single & conf & (rgs.d_pass > 0) & (rgs.n % 2 != 0) & (rgs.epsattr == 0),
         ["f", "n", "peclet", "d_pass", "contact", "roll", "hcr_mean", "hcr_std"]),
    ]
    for name, mask, columns in exports:
        rgs[mask].reset_index(drop=True)[columns].to_csv(output_dir / f"plot_data/{name}.txt", sep=' ')


if __name__ == "__main__":
    msdc_crp_fig()     #MSD with active core
    R_g_crp_fig()      #Rg with active core
    #hcr_ctc_en_fig()   #capture of sticky passive particles
    #hcr_f_fig()        #capture of passive particles (also hcr_n_fig, hcr_var_fig, hcr_ctc_fig, hcr_ctc_alt_fig)

    # Two stars: vctc / clrt / chull (+ _cl variants), vs n or f
    #vctc_f_fig(rf=rfwant, nmol=2)
    #clrt_f_fig(rf=rfwant, nmol=2)
    #chull_f_fig(rf=rfwant, nmol=2)
    #vctc_cl_f_fig(rf=rfwant, nmol=2)
    #clrt_cl_f_fig(rf=rfwant, nmol=2)
    #chull_cl_f_fig(rf=rfwant, nmol=2)
    #vctc_n_fig(rf=rfwant, nmol=2)
    #wrap_f_fig(rf=rfwant, nmol=2)       # wrapping angle (needs analyze_stelle rerun)
    #
    #wrap_cl_f_fig(rf=rfwant, nmol=2)
    #wrap_f_eps_fig(rf=rfwant, nmol=2)
    #wrap_cl_f_eps_fig(rf=rfwant, nmol=2)

    # epsattra=0 vs epsattra!=0, rolling only
    #vctc_f_eps_fig(rf=rfwant, nmol=2)
    #clrt_f_eps_fig(rf=rfwant, nmol=2)
    #chull_f_eps_fig(rf=rfwant, nmol=2)
    #vctc_cl_f_eps_fig(rf=rfwant, nmol=2)
    #clrt_cl_f_eps_fig(rf=rfwant, nmol=2)
    # pair quantities vs core distance, f=3,6 and n=9,11,13, epsattra=0 vs epsattra!=0
    vctc_dist_fig(rf=rfwant, nmol=2)
    clrt_dist_fig(rf=rfwant, nmol=2)
    chull_dist_fig(rf=rfwant, nmol=2)
    wrap_dist_fig(rf=rfwant, nmol=2)
    #chull_cl_f_eps_fig(rf=rfwant, nmol=2)

    # Single star (pe=0 for passive): R_g_n_fig, R_g_f_fig, R_g_nf_fig, arm_ete_n/f/nf_fig, asph_f_fig,
    # rad_n_fig, rad_f_fig(f_want=3), form_n/f_fig, msd_n/f_fig(rf=0), msdc_n/f_fig(rf=0), rmsd_n/f_fig
    #R_g_f_fig(rf=rfwant, nmol=molwant)
    #rad_f_fig(rf=rfwant, nmol=molwant, f_want=3)
    # Need the cdf data (see SOURCES): cdists_n_fig, cdists_f_fig, effpot_calc, effpot_fig
    #export_plot_data()

    plt.show()
