#!/usr/bin/env python
"""
Videos of single runs of the hcr optimisation (same drawing as analysis/video_maker.py).

    python hcr_video.py t12              # optimisation trial 12 (replica 0)
    python hcr_video.py v57 -r 2         # validation run of trial 57, replica 2
    python hcr_video.py v9999 -r all     # validation of the reference parameters, every replica
    python hcr_video.py t0012_r0 --start 8 --skip 2 --ms 100

The runs dump one frame every DUMP_STEPS (hcr_config.py), which is coarse for a video. --resim DUMP
reruns the same run (same restart, parameters and seed, so the same trajectory) dumping every DUMP
steps in data/01_raw/hcr/STUDY/movies, then films that:

    python hcr_video.py t12 --resim 10000 --steps 2000000

Videos go in data/03_analyzed/video/hcr/STUDY/<run>[_d<DUMP>].mp4. The burn-in frames are marked
"burn-in" in the corner; the hcr of each frame is printed next to the time.
"""
import argparse
import re
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from celluloid import Camera  # noqa: E402

import hcr_config as cfg  # noqa: E402
import hcr_sim as hs  # noqa: E402
from stelle.IO import lammpsdump_reader  # noqa: E402
from stelle.stelle_analysis import MarCapProp  # noqa: E402

NAMES = list(cfg.SPACE)
RAW = hs.ROOT / "data" / "01_raw" / "hcr" / cfg.STUDY
OUT = hs.ROOT / "data" / "03_analyzed" / "hcr" / cfg.STUDY
VIDEO = hs.ROOT / "data" / "03_analyzed" / "video" / "hcr" / cfg.STUDY

DIAM = 15  # bead diameter in mm
COLS = np.array([(220, 20, 60), (0, 0, 255), (0, 153, 0), (255, 0, 255)])/255  # one per molecule
CORECOL = np.array([(255, 160, 0)])/255


# ---------------------------------------------------------------- which run
def parse_run(name):
    """'t12', 'v57', 't0012_r1' -> (tag, trial id, replica or None)."""
    m = re.fullmatch(r"([tv])0*(\d+)(?:_r(\d+))?", name)
    if not m:
        raise SystemExit(f"Run '{name}' not understood: use e.g. t12, v57 or t0012_r0")
    return m.group(1), int(m.group(2)), None if m.group(3) is None else int(m.group(3))


def run_params(tag, tid):
    """Optimised parameters of the run, from results.csv / validate.csv."""
    ref = {n: float(cfg.BASE_DETAILS[n]) for n in NAMES}
    for csv in ((OUT / "results.csv",) if tag == "t" else (OUT / "validate.csv", OUT / "results.csv")):
        if csv.exists():
            df = pd.read_csv(csv)
            row = df[df.trial == tid]
            if len(row):
                return {n: float(row.iloc[0][n]) for n in NAMES}
    if tag == "v" and tid == 9999:
        return ref
    raise SystemExit(f"Trial {tid} not found in {OUT}/results.csv (or validate.csv)")


def run_dirs(tag, tid, rep):
    if rep is None:
        dirs = sorted((RAW / "trials").glob(f"{tag}{tid:04d}_r*"))
    else:
        dirs = [RAW / "trials" / f"{tag}{tid:04d}_r{rep}"]
    dirs = [d for d in dirs if d.exists()]
    if not dirs:
        raise SystemExit(f"No run directory {tag}{tid:04d}_r{'*' if rep is None else rep} in {RAW / 'trials'}")
    return dirs


def resimulate(run_dir, details, dump_steps, steps):
    """Rerun run_dir from the base restart with the same seed, dumping every dump_steps."""
    tag, tid, rep = parse_run(run_dir.name)
    seed = 1000*tid + rep + 1  # as in hcr_opt.evaluate
    if steps is None:  # whole original run
        steps = cfg.BURN_STEPS + (cfg.VALIDATE_MEASURE_STEPS if tag == "v" else cfg.MEASURE_STEPS)
    out = RAW / "movies" / f"{run_dir.name}_d{dump_steps}_s{steps}"
    if list(out.glob("*.dat.lammpstrj")) and (out / "log.lammps").exists() \
            and "Total wall time" in (out / "log.lammps").read_text(errors="ignore"):
        print(f"Using existing rerun in {out}")
        return out
    if out.exists():
        shutil.rmtree(out)
    print(f"Rerunning {run_dir.name} for {steps:.2e} steps, one frame every {dump_steps} (seed {seed}) in {out}")
    hs._write_inputs(out, details, cfg.DT, cfg.BASE_STEPS + steps, dump_steps)
    shutil.copy2(RAW / "base" / "latest.restart", out / "latest.restart")
    err = hs._run(out, ["-v", "seed", str(seed), "-v", "restart", "1"], None)
    if err:
        raise SystemExit(f"Rerun failed ({err}), see {out / 'log.lammps'}")
    return out


# ---------------------------------------------------------------- film
def load_traj(run_dir, details):
    dumps = list(run_dir.glob("*.dat.lammpstrj"))
    if not dumps:
        raise SystemExit(f"No trajectory in {run_dir}")
    traj = lammpsdump_reader(dumps[0])
    try:
        hcr = MarCapProp(traj, details).hull_cap_rat
        hcr = pd.Series(hcr.values, index=hcr.index.get_level_values(-1))
    except Exception as e:  # e.g. a frame without passives inside
        print(f"   hcr not computed ({e})")
        hcr = None
    traj = traj.reset_index()
    traj[["x", "y"]] *= DIAM
    # arm index (global over molecules), -1 for cores and passives. Atoms of a molecule are consecutive:
    # core, then each arm (one type 2 graft + n_beads type 3)
    per_mol = 1 + details["functionality"]*(details["n_beads"] + 1)
    local = ((traj.at_id.astype(int) - 1) % per_mol - 1)//(details["n_beads"] + 1)
    traj["p_idx"] = np.where(traj.type.isin([2, 3]), (traj.mol_id.astype(int) - 1)*details["functionality"] + local, -1)
    return traj, hcr


def film(run_dir, details, label, outfile, start=0, skip=1, nframes=None, ms=50):
    traj, hcr = load_traj(run_dir, details)
    timesteps = np.sort(traj.timestep.unique())[start::skip]
    if nframes:
        timesteps = timesteps[:nframes]
    print(f"Filming {len(timesteps)} frames of {run_dir.name}")

    diam_core = details["r_core"]*2*DIAM
    diam_pass = details["r_pass"]*2*DIAM
    big_diam = details["r_conf"]*2*DIAM
    L = big_diam*1.1
    f = details["functionality"]

    fig, ax = plt.subplots(figsize=(8, 8.6))
    camera = Camera(fig)
    ax.set_xlabel("x[mm]", fontsize=20)
    ax.set_ylabel("y[mm]", fontsize=20)
    ax.set_aspect(1)
    ax.tick_params(axis="both", which="major", labelsize=20)
    ax.set_xlim(-L/2, L/2)
    ax.set_ylim(-L/2, L/2)
    ax.set_title(label, fontsize=9, family="monospace")
    fig.tight_layout()
    px = ax.get_window_extent().width/L*72./fig.dpi  # points per mm
    s = (DIAM*px)**2
    s2 = (DIAM*.2*px)**2
    s_core = (diam_core*px)**2
    S = (big_diam*px)**2
    s_pass = (diam_pass*px)**2
    burn_end = cfg.BASE_STEPS + cfg.BURN_STEPS

    grouped = traj.groupby("timestep")
    for t in timesteps:
        d = grouped.get_group(t)
        core, graft, bead, pas = (d[d.type == k] for k in (1, 2, 3, 4))
        ax.scatter(0, 0, s=S, edgecolors="blue", color="lightblue")
        ax.scatter(core.x, core.y, s=s_core, edgecolors="k", color=CORECOL, lw=2)
        for arm in range(f*details["n_mol"]):
            a = d[d.p_idx == arm]
            ax.plot(a.x, a.y, color=COLS[arm//f % len(COLS)], lw=2)
        ax.scatter(graft.x, graft.y, s=s2, edgecolors="k", color=COLS[graft.p_idx.values//f % len(COLS)])
        ax.scatter(bead.x, bead.y, s=s, edgecolors=COLS[bead.p_idx.values//f % len(COLS)], color="w", lw=2)
        ax.scatter(bead.x + np.cos(bead.theta)*DIAM*.25, bead.y + np.sin(bead.theta)*DIAM*.25, s=s*.09, color="k")
        if details["d_pass"] != 0:
            ax.scatter(pas.x, pas.y, s=s_pass, edgecolors="k", color="w", lw=2)
            if details["cap_pe"] != 0:
                ax.scatter(pas.x + np.cos(pas.theta)*diam_pass*.25, pas.y + np.sin(pas.theta)*diam_pass*.25,
                           s=s*.09, color="k")
        if details["core_pe"] != 0:
            ax.scatter(core.x + np.cos(core.theta)*DIAM*.25, core.y + np.sin(core.theta)*DIAM*.25, s=s*.09, color="k")
        txt = f"{(t - cfg.BASE_STEPS)*cfg.DT:.1f}" + r"$ s$"
        if hcr is not None and t in hcr.index:
            txt += f"   hcr = {hcr[t]:.2f}"
        ax.text(0.01, .95, txt, color="k", transform=ax.transAxes, fontsize=20)
        if t <= burn_end:
            ax.text(0.99, .95, "burn-in", color="gray", ha="right", transform=ax.transAxes, fontsize=16)
        camera.snap()

    outfile.parent.mkdir(parents=True, exist_ok=True)
    camera.animate(interval=ms).save(outfile)
    plt.close(fig)
    print(f"   -> {outfile}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="t<trial> or v<trial> (validation), optionally with _r<replica>")
    p.add_argument("-r", "--rep", default="0", help="replica number, or 'all' (default 0; ignored if the run name has _r)")
    p.add_argument("--start", type=int, default=0, help="first frame")
    p.add_argument("--skip", type=int, default=1, help="use one frame every SKIP")
    p.add_argument("--nframes", type=int, default=None, help="at most NFRAMES frames")
    p.add_argument("--ms", type=int, default=50, help="ms per frame in the video")
    p.add_argument("--resim", type=int, default=None, metavar="DUMP",
                   help="rerun the run dumping every DUMP steps and film that")
    p.add_argument("--steps", type=float, default=None,
                   help="with --resim: steps after the restart (default: the whole original run)")
    a = p.parse_args()

    for name in a.runs:
        tag, tid, rep = parse_run(name)
        if rep is None and a.rep != "all":
            rep = int(a.rep)
        params = run_params(tag, tid)
        details = {**cfg.BASE_DETAILS, **params}
        label = f"{cfg.STUDY}  {tag}{tid:04d}\n" + "  ".join(f"{n.replace('_pass', '')}={v:.3g}"
                                                             for n, v in params.items())
        for run_dir in run_dirs(tag, tid, rep):
            src, suffix = run_dir, ""
            if a.resim:
                steps = None if a.steps is None else int(a.steps)
                src = resimulate(run_dir, details, a.resim, steps)
                suffix = f"_d{a.resim}"
            film(src, details, f"{label}  ({run_dir.name.split('_')[1]})", VIDEO / f"{run_dir.name}{suffix}.mp4",
                 a.start, a.skip, a.nframes, a.ms)


if __name__ == "__main__":
    main()
