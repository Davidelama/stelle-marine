"""
Short LAMMPS runs that measure the hull capture ratio (hcr) for a set of passive friction parameters.

A base run (confinement + thermalisation, done once per study) writes latest.restart. Each trial
restarts from it with the new type 4 coefficients, discards BURN_STEPS and averages hcr over the
following frames, with the same LAMMPS template and capture analysis as the main stelle pipeline.
"""
import os
import shutil
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "stelle"))  # builder.py imports "IO" directly
import builder as ds  # noqa: E402
from stelle.IO import lammpsdump_reader  # noqa: E402
from stelle.stelle_analysis import MarCapProp  # noqa: E402

LMP = ROOT / "bin" / "lmp_mpi_25"
TEMPLATES = ds.builderdir / "templates"


def _input(details, dt, runtime, dump_steps):
    """LammpsLangevinInput for these details (the passive positions of the daisy are not used)."""
    daisy = ds.DaisyBuilder(deepcopy(details)).build_system()
    lmp = ds.LammpsLangevinInput(daisy, timestep=dt, runtime=runtime, restime=2_000_000_000,
                                 dumptime=dump_steps, dumptime_angle=dump_steps, dumptime_msd=2**23)
    # builder rounds the rolling coefficients to 0/1 decimals, keep them exact here
    lmp.rollingpass = f"rolling sds {lmp.krp:.8g} {lmp.erp:.8g} {lmp.mrp:.8g}"
    return daisy, lmp


def _write_inputs(outdir, details, dt, runtime, dump_steps, datafile=False):
    outdir.mkdir(parents=True, exist_ok=True)
    daisy, lmp = _input(details, dt, runtime, dump_steps)
    lmp.to_file(outdir / "in.lmp")
    for tmpl in ("confinement.lmp", "confinement_restart.lmp"):
        ds.SimulationRenderer._render(TEMPLATES, tmpl, vars(lmp), outdir / tmpl)
    for f in (TEMPLATES / "lammps_includes").glob("*.lmp"):
        shutil.copy2(f, outdir)
    ds.logtimer(2**23, runtime + 2**23, outdir / "logtime.txt")
    if datafile:
        ds.LammpsDatafile(daisy).to_file(outdir / "start.dat")
    return lmp.name


def _run(outdir, args, timeout):
    """Run LAMMPS in outdir on one core. Returns an error message or None."""
    cmd = ["mpirun", "-np", "1", str(LMP), "-screen", "none", "-v", "time", "99:00:00", *args, "-in", "in.lmp"]
    try:
        res = subprocess.run(cmd, cwd=outdir, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "timeout"
    log = (outdir / "log.lammps").read_text(errors="ignore") if (outdir / "log.lammps").exists() else ""
    err = [l for l in log.splitlines() if l.startswith("ERROR")]
    if res.returncode != 0 or err:
        return err[0] if err else f"exit code {res.returncode}"
    return None


def prepare_base(base_dir, details, dt, base_steps, timeout=7200):
    """Confinement + thermalisation with the reference parameters, writes base_dir/latest.restart."""
    if (base_dir / "latest.restart").exists():
        return
    print(f"Preparing base configuration in {base_dir}")
    _write_inputs(base_dir, details, dt, base_steps, base_steps, datafile=True)
    err = _run(base_dir, ["-v", "seed", str(details["seed_start"] or 1), "-v", "minimize", "1",
                          "-v", "datafile", "start.dat"], timeout)
    if err or not (base_dir / "latest.restart").exists():
        raise RuntimeError(f"Base run failed ({err}), see {base_dir / 'log.lammps'}")


def hcr_series(trial_dir, details):
    """hcr of every dumped frame, indexed by timestep."""
    dumps = list(trial_dir.glob("*.dat.lammpstrj"))
    if not dumps:
        return None
    traj = lammpsdump_reader(dumps[0])
    return MarCapProp(traj, details).hull_cap_rat


def run_trial(trial_dir, details, seed, cfg, measure_steps=None):
    """One replica. Returns dict with the hcr of each block after the burn-in, or the error."""
    measure_steps = measure_steps or cfg.MEASURE_STEPS
    base_dir = trial_dir.parent.parent / "base"
    if trial_dir.exists():
        shutil.rmtree(trial_dir)
    total = cfg.BASE_STEPS + cfg.BURN_STEPS + measure_steps
    _write_inputs(trial_dir, details, cfg.DT, total, cfg.DUMP_STEPS)
    shutil.copy2(base_dir / "latest.restart", trial_dir / "latest.restart")
    err = _run(trial_dir, ["-v", "seed", str(seed), "-v", "restart", "1"], cfg.TIMEOUT)
    if err:
        return {"error": err}
    try:
        hcr = hcr_series(trial_dir, details)
    except Exception as e:  # unreadable/empty dump
        return {"error": f"analysis: {e}"}
    if hcr is None:
        return {"error": "no trajectory"}
    hcr = hcr[hcr.index.get_level_values(-1) > cfg.BASE_STEPS + cfg.BURN_STEPS]
    if len(hcr) == 0:
        return {"error": "no frames after burn-in"}
    nblk = max(1, int(round(measure_steps/cfg.BLOCK_STEPS)))
    blocks = [b.mean() for b in np.array_split(hcr.values, nblk) if len(b)]
    return {"blocks": blocks}


def summarize(results):
    """Pool the blocks of the replicas: mean, standard error, number of blocks and failures."""
    blocks = np.concatenate([r["blocks"] for r in results if "blocks" in r]) if any("blocks" in r for r in results) \
        else np.array([])
    errors = [r["error"] for r in results if "error" in r]
    if len(blocks) == 0:
        return {"hcr": np.nan, "sem": np.nan, "nblocks": 0, "error": "; ".join(errors)}
    sem = blocks.std(ddof=1)/np.sqrt(len(blocks)) if len(blocks) > 1 else np.nan
    return {"hcr": blocks.mean(), "sem": sem, "nblocks": len(blocks), "error": "; ".join(errors)}
