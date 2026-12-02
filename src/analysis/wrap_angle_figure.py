#!/usr/bin/env python
"""
Figure explaining the wrapping angle: snapshots of pairs of stars, with the beads touching the
other star, the rays from the wrapped core and the covered arc. Edit the parameters below.
"""
import json
import os
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Wedge

root_dir = Path(os.path.dirname(os.path.abspath(__file__))).parent.parent
sys.path.insert(0, str(root_dir / 'src'))
from stelle.analysis_pipeline import AnalysisPipeline
from stelle.IO import get_name
from stelle.stelle_analysis import wrap_geometry

# ---------------------------------------------------------------- parameters
# The run is the one described by stelle_parameters.json (next to this script).
with open(Path(__file__).resolve().parent / "stelle_parameters.json", "r") as f:
    SIM = get_name(json.load(f))
# One dict per panel:
#   sim:      run directory in data/01_raw/stelle (with or without the "mar_" prefix)
#   timestep: frame to draw, or None to pick the frame whose wrapping angle is closest to target
#   target:   wrapping angle in degrees, used when timestep is None
#   title:    panel title (the core distance is appended)
# e.g. for n005_f003_..._mols002_pe2.3_rf10.0_..._ctc_rll the frames 1860000000, 420000000 and
# 220000000 give the three cases below.
PANELS = [
    dict(sim=SIM, timestep=None, target=30, title="side contact"),
    dict(sim=SIM, timestep=None, target=80, title="wrapping"),
    dict(sim=SIM, timestep=None, target=140, title="collapse"),
]
MIN_TIMESTEP = 0          # ignore earlier frames when searching for a target angle (e.g. equilibration)
MIN_CORE_DIST = None      # if set, only frames with the cores at least this far apart are searched
DIST_CONTACT = 1.5        # contact distance, as in stelle_analysis.wrap_func
OUTPUT_NAME = "wrap_"+SIM  # saved as .png and .pdf in data/03_analyzed/stelle
LETTERS = "abcdefgh"
# Colours as in snapshot_maker.py
MOL_COLORS = np.array([(220, 20, 60), (0, 0, 255), (0, 153, 0), (255, 0, 255)])/255  # per star (cycled)
CORE_COLOR = np.array((255, 160, 0))/255
# ----------------------------------------------------------------------------

plt.rcParams["text.usetex"] = True
plt.rc('font', **{'family': 'serif', 'serif': ['Times']})
DIAM = 15                 # bead diameter in mm (simulation unit of length)
R_BEAD = 0.5              # radii in simulation units, as in snapshot_maker.py
R_PIN = 0.1

def load_run(sim):
    name = sim if sim.startswith("mar_") else "mar_" + sim
    if not (root_dir / 'data/01_raw/stelle' / name).is_dir():
        raise FileNotFoundError(f"No run {name} in data/01_raw/stelle (check stelle_parameters.json)")
    pipeline = AnalysisPipeline(root_dir / 'data/01_raw/stelle' / name, 2)
    if pipeline.details["n_mol"] < 2:
        raise ValueError(f"{name} has a single star, there is nothing to wrap")
    return pipeline.details, pipeline.traj  # all particles: cores, pins, monomers, passive particles

def frame(traj, timestep):
    return traj.xs(timestep, level="timestep")

def star_beads(g):
    """Cores and monomers (odd types), as used by the analysis."""
    return g[g.type % 2 == 1]

def arm_index(star, details):
    """Arm of each particle of one star (0 for the core), from the order of at_id: each arm
    starts at its pin (type 2) if present, otherwise after n_beads monomers."""
    star = star.sort_values("at_id")
    if (star.type == 2).any():
        arm = (star.type == 2).cumsum()
    else:
        arm = (star.at_id - star.at_id.min() - 1) // details["n_beads"] + 1
    return arm.where(star.type != 1, 0)

def core_distance(g):
    """Closest pair of cores in the frame."""
    cores = g.loc[g.type == 1, ["x", "y"]].values
    d = np.linalg.norm(cores[:, None] - cores[None], axis=-1)
    return d[np.triu_indices(len(cores), 1)].min()

def pick_timestep(traj, target):
    """Frame whose wrapping angle is closest to target (degrees)."""
    best, best_err = None, np.inf
    for ts in traj.index.get_level_values("timestep").unique():
        if ts < MIN_TIMESTEP:
            continue
        g = frame(traj, ts)
        if MIN_CORE_DIST is not None and core_distance(g) < MIN_CORE_DIST:
            continue
        geo = wrap_geometry(star_beads(g), DIST_CONTACT)
        angle = 0 if geo is None else np.degrees(geo["angle"])
        if abs(angle - target) < best_err:
            best, best_err = ts, abs(angle - target)
    return best

def color(mol):
    return MOL_COLORS[(int(mol) - 1) % len(MOL_COLORS)]

def time_unit(details):
    """Integration time step, as in snapshot_maker.py."""
    return min(0.001, 0.01/details["gamma"]) if details["brownian"] == 0 else 0.0001

def draw(ax, details, g, title, timestep):
    """One snapshot in the style of snapshot_maker.py (lengths in mm), with the wrapping construction."""
    geo = wrap_geometry(star_beads(g), DIST_CONTACT)   # in simulation units
    touching = np.zeros(len(g), dtype=bool)
    if geo is not None:  # rows of the wrapper's beads that touch the wrapped star
        xy_all = g[["x", "y"]].values
        touching = (g.mol_id.values == geo["wrapper"]) & (
            np.abs(xy_all[:, None, :] - geo["points"][None]).sum(-1).min(1) < 1e-9)
    g = g.assign(x=g.x*DIAM, y=g.y*DIAM)

    if details["r_conf"] != 0:  # confinement
        ax.add_patch(Circle((0, 0), details["r_conf"]*DIAM, fc="lightblue", ec="blue", zorder=0))
    for mol, star in g[g.type != 4].groupby("mol_id"):
        star = star.sort_values("at_id")
        arms = arm_index(star, details)
        for _, arm in star[arms > 0].groupby(arms[arms > 0]):  # arm lines through pin and monomers
            ax.plot(arm.x, arm.y, color=color(mol), lw=2, zorder=5)
    for i, (_, p) in enumerate(g.iterrows()):
        if p.type == 1:
            ax.add_patch(Circle((p.x, p.y), details["r_core"]*DIAM, fc=CORE_COLOR, ec="k", lw=2, zorder=2))
        elif p.type == 2:
            ax.add_patch(Circle((p.x, p.y), R_PIN*DIAM, fc=color(p.mol_id), ec="k", lw=1, zorder=2.5))
        elif p.type == 3:
            fc = color(p.mol_id) if touching[i] else "w"
            ax.add_patch(Circle((p.x, p.y), R_BEAD*DIAM, fc=fc, ec=color(p.mol_id), lw=2, zorder=2))
            ax.add_patch(Circle((p.x + np.cos(p.theta)*DIAM*.25, p.y + np.sin(p.theta)*DIAM*.25), .15*DIAM,
                                fc="k", ec="none", zorder=2.5))  # orientation
        elif p.type == 4:
            ax.add_patch(Circle((p.x, p.y), details["r_pass"]*DIAM, fc="w", ec="k", lw=2, zorder=2))

    # frame on the stars involved in the wrapping (or all stars); the rest may fall outside
    shown = star_beads(g)
    if geo is not None:
        shown = shown[shown.mol_id.isin([geo["wrapper"], geo["wrapped"]])]
    xy = shown[["x", "y"]].values
    lo, hi = xy.min(0), xy.max(0)

    if geo is None:
        ax.text(.5, .05, r"no contact, $\theta_w=0$", fontsize=18, ha="center", transform=ax.transAxes)
    else:
        c, pts = geo["core"]*DIAM, geo["points"]*DIAM
        R = np.linalg.norm(pts - c, axis=1).max() + DIAM
        t1 = np.degrees(geo["start"])
        t2 = t1 + np.degrees(geo["angle"])
        # covered arc (shaded, solid) and largest gap (dotted)
        ax.add_patch(Wedge(c, R, t1, t2, fc="0.3", alpha=.2, ec="none", zorder=0.5))
        arc = np.radians(np.linspace(t1, t2, 200))
        ax.plot(c[0] + R*np.cos(arc), c[1] + R*np.sin(arc), c="k", lw=2.5, zorder=3)
        gap = np.radians(np.linspace(t2, t1 + 360, 200))
        ax.plot(c[0] + R*np.cos(gap), c[1] + R*np.sin(gap), c="k", lw=1.2, ls=":", zorder=3)
        # rays from the wrapped core to the touching beads
        for q in pts:
            ax.plot([c[0], q[0]], [c[1], q[1]], c="k", lw=.8, ls="--", zorder=3)
        ax.plot(*c, marker="+", c="k", ms=14, mew=2.5, zorder=5)
        mid = np.radians((t1 + t2) / 2)
        ax.text(c[0] + (R + 1.6*DIAM)*np.cos(mid), c[1] + (R + 1.6*DIAM)*np.sin(mid),
                rf"$\theta_w={np.degrees(geo['angle']):.0f}^\circ$", fontsize=20, ha="center", va="center",
                zorder=6, bbox=dict(fc="white", ec="none", alpha=.85, pad=1))
        lo, hi = np.minimum(lo, c - R), np.maximum(hi, c + R)

    mid, half = (lo + hi) / 2, (hi - lo).max() / 2 + 2.2*DIAM
    ax.set_xlim(mid[0] - half, mid[0] + half)
    ax.set_ylim(mid[1] - half, mid[1] + half)
    ax.set_aspect(1)
    ax.set_xlabel("x[mm]", fontsize=20)
    ax.set_ylabel("y[mm]", fontsize=20)
    ax.tick_params(axis='both', which='major', labelsize=20)
    ax.set_title(title + rf" ($d_c={core_distance(star_beads(g)):.0f}$ mm)", fontsize=20)
    ax.text(0.02, .03, f"{timestep*time_unit(details):g}" + r"$ \tau$", color="k", transform=ax.transAxes,
            fontsize=18, zorder=7, bbox=dict(fc="white", ec="none", alpha=.85, pad=1))

if __name__ == '__main__':
    output_dir = root_dir / 'data/03_analyzed/wrapping'
    output_dir.mkdir(parents=True, exist_ok=True)
    runs = {}
    fig, axes = plt.subplots(1, len(PANELS), figsize=(6.5*len(PANELS), 7), squeeze=False)
    for ax, panel, letter in zip(axes[0], PANELS, LETTERS):
        if panel["sim"] not in runs:
            runs[panel["sim"]] = load_run(panel["sim"])
        details, traj = runs[panel["sim"]]
        ts = panel["timestep"] if panel["timestep"] is not None else pick_timestep(traj, panel["target"])
        print(f'{letter}: {panel["sim"]}, timestep {ts}')
        draw(ax, details, frame(traj, ts), panel["title"], ts)
        ax.text(.03, .95, letter, fontsize=24, transform=ax.transAxes, va="top", zorder=7,
                bbox=dict(fc="white", ec="none", alpha=.85, pad=1))

    handles = [Line2D([], [], marker="o", ls="", mfc=MOL_COLORS[0], mec=MOL_COLORS[0], mew=2, ms=12,
                      label=rf"monomer touching the other star ($r<{DIST_CONTACT*DIAM:g}$ mm)"),
               Line2D([], [], c="k", lw=2.5, label=r"arc covered: $\theta_w = 2\pi - $ largest gap"),
               Line2D([], [], c="k", lw=1.2, ls=":", label="largest angular gap"),
               Line2D([], [], marker="+", ls="", c="k", ms=14, mew=2.5, label="core of the wrapped star")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=15, frameon=False, bbox_to_anchor=(.5, -.09))
    fig.tight_layout()
    fig.savefig(output_dir / f"{OUTPUT_NAME}.png", bbox_inches="tight", dpi=300)
    plt.show()
