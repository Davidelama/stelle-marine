#!/usr/bin/env python
"""
Maximise the hull capture ratio (hcr) over the passive (type 4) friction coefficients.

    python hcr_opt.py optimize   # run / resume the optimisation (settings in hcr_config.py)
    python hcr_opt.py validate   # longer runs of the best candidates
    python hcr_opt.py report     # summary table and plots

Runs go in data/01_raw/hcr/STUDY, results (results.csv, validate.csv, plots) in data/03_analyzed/hcr/STUDY.
"""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import qmc

import hcr_config as cfg
import hcr_sim as hs
from gp import GP

NAMES = list(cfg.SPACE)
RAW = hs.ROOT / "data" / "01_raw" / "hcr" / cfg.STUDY
OUT = hs.ROOT / "data" / "03_analyzed" / "hcr" / cfg.STUDY
RESULTS = OUT / "results.csv"


# ---------------------------------------------------------------- unit cube <-> parameters
def to_params(u):
    p = {}
    for x, name in zip(u, NAMES):
        lo, hi, log = cfg.SPACE[name]
        p[name] = float(np.exp(np.log(lo) + x*(np.log(hi) - np.log(lo))) if log else lo + x*(hi - lo))
    return p


def to_unit(p):
    u = []
    for name in NAMES:
        lo, hi, log = cfg.SPACE[name]
        u.append((np.log(p[name]) - np.log(lo))/(np.log(hi) - np.log(lo)) if log else (p[name] - lo)/(hi - lo))
    return np.clip(u, 0, 1)


def load():
    return pd.read_csv(RESULTS) if RESULTS.exists() else pd.DataFrame()


# ---------------------------------------------------------------- evaluation
def evaluate(batch, pool, tag="t", n_rep=cfg.N_REP, measure_steps=None):
    """Evaluate a list of (trial id, params) with n_rep replicas each, all in parallel."""
    jobs = {}
    for tid, params in batch:
        details = {**cfg.BASE_DETAILS, **params}
        for r in range(n_rep):
            trial_dir = RAW / "trials" / f"{tag}{tid:04d}_r{r}"
            jobs[tid, r] = pool.submit(hs.run_trial, trial_dir, details, 1000*tid + r + 1, cfg, measure_steps)
    rows = []
    for tid, params in batch:
        summ = hs.summarize([jobs[tid, r].result() for r in range(n_rep)])
        rows.append({"trial": tid, **params, **summ})
    return pd.DataFrame(rows)


def fit_gp(df):
    """GP on all finished trials. Failed runs count as hcr = 0 (no capture)."""
    ok = df.copy()
    ok["hcr"] = ok["hcr"].fillna(0.0)
    sem2 = ok["sem"]**2
    typical = np.nanmedian(sem2) if np.isfinite(sem2).any() else 1e-4
    noise = sem2.fillna(typical).values
    X = np.array([to_unit(row) for _, row in ok[NAMES].iterrows()])
    return GP(X, ok["hcr"].values, noise)


def optimize():
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    hs.prepare_base(RAW / "base", cfg.BASE_DETAILS, cfg.DT, cfg.BASE_STEPS)
    df = load()
    if len(df) and set(NAMES) - set(df.columns):
        raise SystemExit(f"{RESULTS} was made with a different SPACE: change STUDY in hcr_config.py")
    rng = np.random.default_rng(len(df))
    q = max(1, cfg.N_WORKERS // cfg.N_REP)  # parameter sets per batch
    # initial design: the reference parameters, then a Latin hypercube
    init = [{n: float(cfg.BASE_DETAILS[n]) for n in NAMES}]
    init += [to_params(u) for u in qmc.LatinHypercube(d=len(NAMES), seed=0).random(cfg.N_INIT)]
    with ThreadPoolExecutor(cfg.N_WORKERS) as pool:
        while len(df) < cfg.N_TRIALS:
            start = len(df)
            batch = init[start:start + q]
            if len(batch) < q and start > 0:  # fill the batch with GP suggestions
                batch += [to_params(u) for u in fit_gp(df).suggest(q - len(batch), rng)]
            batch = batch[:cfg.N_TRIALS - start]
            t0 = time.time()
            new = evaluate(list(enumerate(batch, start)), pool)
            new["wall_s"] = (time.time() - t0)/len(batch)
            df = pd.concat([df, new], ignore_index=True)
            df.to_csv(RESULTS, index=False)
            best = df.loc[df.hcr.idxmax()] if df.hcr.notna().any() else None
            print(f"[{len(df)}/{cfg.N_TRIALS}] batch hcr: {np.round(new.hcr.values, 3)}  "
                  f"best observed: {best.hcr:.3f} ± {best['sem']:.3f} (trial {int(best.trial)})"
                  if best is not None else f"[{len(df)}/{cfg.N_TRIALS}] all failed so far", flush=True)
            for _, r in new[new.error.fillna("") != ""].iterrows():
                print(f"   trial {int(r.trial)}: {r.error}")
    report()


def candidates(df, k):
    """k distinct parameter sets with the highest GP mean among the evaluated ones."""
    gp = fit_gp(df)
    X = np.array([to_unit(row) for _, row in df[NAMES].iterrows()])
    mu, s = gp.predict(X)
    out = df.assign(gp_mean=mu, gp_std=s).sort_values("gp_mean", ascending=False)
    return out.head(k)


def validate():
    df = load()
    if df.empty:
        raise SystemExit("No results yet: run optimize first")
    top = candidates(df, cfg.VALIDATE_TOP)
    ref = {n: float(cfg.BASE_DETAILS[n]) for n in NAMES}
    batch = [(int(r.trial), {n: r[n] for n in NAMES}) for _, r in top.iterrows()]
    if not any(np.allclose(to_unit(p), to_unit(ref)) for _, p in batch):
        batch.append((9999, ref))  # reference parameters, for comparison
    print(f"Validating trials {[t for t, _ in batch]} with {cfg.VALIDATE_REP} replicas of "
          f"{cfg.VALIDATE_MEASURE_STEPS:.1e} steps")
    with ThreadPoolExecutor(cfg.N_WORKERS) as pool:
        val = evaluate(batch, pool, tag="v", n_rep=cfg.VALIDATE_REP, measure_steps=cfg.VALIDATE_MEASURE_STEPS)
    val.to_csv(OUT / "validate.csv", index=False)
    print(val[["trial", "hcr", "sem", "nblocks", "error"] + NAMES].to_string(index=False))


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = load()
    if df.empty:
        raise SystemExit("No results yet")
    pd.set_option("display.width", 200)
    print("\nBest observed:")
    print(df.sort_values("hcr", ascending=False).head(5)[["trial", "hcr", "sem"] + NAMES].to_string(index=False))
    if len(df) > len(NAMES) + 2:
        top = candidates(df, 5)
        print("\nHighest GP prediction (less sensitive to lucky runs):")
        print(top[["trial", "gp_mean", "gp_std", "hcr", "sem"] + NAMES].to_string(index=False))
        gp = fit_gp(df)
        print("\nGP length scales (short = hcr depends strongly on the parameter, >~2 = hardly at all):")
        print("  " + "  ".join(f"{n}={l:.2f}" for n, l in zip(NAMES, gp.ls)))

    fig, ax = plt.subplots(1, 1, figsize=(6, 4))
    ax.errorbar(df.trial, df.hcr, yerr=df["sem"], fmt="o", ms=3)
    ax.plot(df.trial, df.hcr.cummax(), "k-", lw=1)
    ax.set_xlabel("trial")
    ax.set_ylabel("hcr")
    fig.savefig(OUT / "convergence.png", bbox_inches="tight", dpi=150)

    nc = 4
    nr = int(np.ceil(len(NAMES)/nc))
    fig, axs = plt.subplots(nr, nc, figsize=(4*nc, 3.2*nr), sharey=True, squeeze=False)
    for a, n in zip(axs.flat, NAMES):
        a.errorbar(df[n], df.hcr, yerr=df["sem"], fmt="o", ms=3, c="C0")
        a.axvline(cfg.BASE_DETAILS[n], c="gray", ls="--", lw=1)
        if cfg.SPACE[n][2]:
            a.set_xscale("log")
        a.set_xlabel(n)
    for a in axs.flat[len(NAMES):]:
        a.axis("off")
    for a in axs[:, 0]:
        a.set_ylabel("hcr")
    fig.savefig(OUT / "params.png", bbox_inches="tight", dpi=150)
    print(f"\nPlots in {OUT}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["optimize", "validate", "report"])
    {"optimize": optimize, "validate": validate, "report": report}[p.parse_args().command]()
