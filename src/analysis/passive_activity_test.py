#!/usr/bin/env python
"""
Checks the self-propulsion speed and the rotational diffusion of the passive (type 4) particles
against the input parameters, using only the stretches of trajectory where a particle touches
nothing (no other particle, no wall).

    python passive_activity_test.py [run directory names in data/01_raw/stelle ...]

Without arguments it uses every run with self-propelled passives (_cpp in the name).

Data: the *_msd.lammpstrj dump. Its frames are log-spaced inside blocks of P steps
(offsets 0, 1, 2, 4, ..., P/2, then the next block), so short lags are well resolved.

Free stretches, with c the clearance (surface distance to the nearest particle or to the wall) and
V_REL a bound on the relative speed of two particles:
- before the reference frame r (history): free between consecutive frames if c > 0 in both and
  c_k + c_{k+1} > V_REL * gap; required from REF_MIN steps before r, so that the velocity and the
  angular velocity have relaxed after the last possible collision;
- after it (the measured lag t): c_r > V_REL * t + MARGIN, decided at r only. Using later frames
  would bias the sample towards particles that did not move towards obstacles.

Measured, with t the lag:
  P(t) = < (r(t) - r(0)) . e(0) >     displacement along the initial orientation
  C(t) = < cos(theta(t) - theta(0)) >  orientation correlation
Model (Langevin, as in fix langevin/trot): rotation with friction time tau_r and
<dtheta^2> = 2 Dr [t - tau_r (1 - exp(-t/tau_r))], so C(t) = exp(-<dtheta^2>/2); the velocity
relaxes to v0 e(t) with time tau, so P(t) = v0 int_0^t ds int_-inf^s dw exp(-(s-w)/tau)/tau C(w).
Dr is fitted to C with tau_r fixed, then v0 to P. Errors: bootstrap over blocks.

Expected values are computed from what LAMMPS received (the .lmp variables):
  v0 = cap_peclet * damp_pass / m                (propulsion force / translational friction)
  Dr = trot_pass / (I * gamma_r),  gamma_r = (10/3) / damp_rot_pass   (fix_langevin_trot.cpp)
with m = (2 r_pass)^3 (checked with LAMMPS: density 6/pi, volume formula also in 2d) and
I = 0.4 m r_pass^2. They should equal the parameters cap_pe and Drotpass (builder.py).
"""
import re
import sys
import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from scipy.optimize import minimize_scalar

root_dir = Path(os.path.dirname(os.path.abspath(__file__))).parent.parent
sys.path.insert(0, str(root_dir / 'src'))
from stelle.IO import lammpsdump_reader, get_details

RAW = root_dir / "data/01_raw/stelle"
OUT = root_dir / "data/03_analyzed/stelle/passive_activity"

V_REL = 7.0      # bound on the relative speed of two particles (sigma/s): two passives head-on ~2 v0
MARGIN = 0.05    # extra clearance (sigma)
REF_MIN = 1000   # minimum steps between the block start and the reference frame (> 3 tau)
N_BOOT = 300


# ---------------------------------------------------------------- inputs
def lmp_vars(run):
    """Numeric 'variable x equal/index value' lines of the LAMMPS input (products evaluated)."""
    out = {}
    lmp = run / (run.name + ".lmp")
    if not lmp.exists():  # e.g. renamed run folders: the input is the .lmp that sets dt
        lmp = next(f for f in run.glob("*.lmp") if "variable dt " in f.read_text())
    for line in lmp.read_text().splitlines():
        m = re.match(r"variable\s+(\w+)\s+(?:equal|index)\s+([-+0-9.eE*]+)\s*(#.*)?$", line.strip())
        if m:
            try:
                out[m.group(1)] = float(np.prod([float(x) for x in m.group(2).split("*")]))
            except ValueError:
                pass
    return out


def expected(run):
    """Expected v0 and Dr, and the geometry, from the LAMMPS input (the folder name is rounded)."""
    v = lmp_vars(run)
    r_pass = v["sigma_pass"]/2
    m = (2*r_pass)**3
    inertia = 0.4*m*r_pass**2
    gamma_r = (10/3)/v["damp_rot_pass"]  # rotational friction / I
    return {"v0": v.get("cap_peclet", 0.0)*v["damp_pass"]/m, "Dr": v["trot_pass"]/(inertia*gamma_r),
            "tau": v["damp_pass"], "tau_r": 1/gamma_r, "dt": v["dt"], "P": 2**int(np.log2(v["dumptime_msd"])),
            "r_pass": r_pass, "r_core": v["sigma_core"]/2, "r_conf": v["end_radius"]}


# ---------------------------------------------------------------- trajectory
def load(run):
    f = next(run.glob("*_msd.lammpstrj"))
    tr = lammpsdump_reader(f, cols=('at_id', 'type', 'x', 'y', 'theta'))
    ts = tr.index.get_level_values("timestep").unique().values
    nat = len(tr)//len(ts)
    arr = tr[["x", "y", "theta"]].values.reshape(len(ts), nat, 3)
    types = tr["type"].values[:nat]
    return ts, arr[..., :2], arr[..., 2], types


def clearance(pos, types, g, chunk=1000):
    """Surface distance of every passive to the nearest particle or to the wall, per frame."""
    radius = np.select([types == 1, types == 3, types == 4], [g["r_core"], 0.5, g["r_pass"]], 0.0)
    obst = types != 2  # pins sit inside the cores
    ip = np.where(types == 4)[0]
    io = np.where(obst)[0]
    out = np.empty((len(pos), len(ip)))
    rsum = radius[ip][:, None] + radius[io][None, :]
    self_mask = ip[:, None] == io[None, :]
    for s in range(0, len(pos), chunk):
        p = pos[s:s + chunk]
        dist = np.linalg.norm(p[:, ip, None, :] - p[:, None, io, :], axis=-1) - rsum
        dist[:, self_mask] = np.inf
        wall = g["r_conf"] - np.linalg.norm(p[:, ip], axis=-1) - g["r_pass"]
        out[s:s + chunk] = np.minimum(dist.min(-1), wall)
    return out, ip


def samples(ts, pos, theta, clear, ip, P):
    """(block, lag steps, displacement along e(0), cos dtheta) of every free reference/later pair,
    lags up to one block length P (see the module docstring)."""
    gap = np.diff(ts)[:, None]
    ok = (clear[:-1] > 0) & (clear[1:] > 0) & (clear[:-1] + clear[1:] > V_REL*gap*DT)
    bad = np.vstack([np.zeros((1, ok.shape[1]), int), np.cumsum(~ok, axis=0)])  # bad[k]: failures before frame k
    block = ts//P
    rows = []
    for r in range(len(ts)):
        h = np.searchsorted(ts, ts[r] - REF_MIN, side="right") - 1  # last frame >= REF_MIN steps before r
        if h < 0:
            continue
        e = np.stack([np.cos(theta[r, ip]), np.sin(theta[r, ip])], -1)
        k = r + 1
        past = bad[r] == bad[h]  # no failed step between frame h and frame r
        while k < len(ts) and ts[k] - ts[r] <= P:
            free = past & (clear[r] > V_REL*(ts[k] - ts[r])*DT + MARGIN)
            if not free.any():
                break  # the required clearance only grows with k
            disp = ((pos[k, ip] - pos[r, ip])*e).sum(-1)
            dth = np.cos(theta[k, ip] - theta[r, ip])
            for j in np.where(free)[0]:
                rows.append((block[r], ts[k] - ts[r], disp[j], dth[j]))
            k += 1
    return np.array(rows)


# ---------------------------------------------------------------- model
def corr(t, Dr, tau_r):
    t = np.abs(t)
    return np.exp(-Dr*(t - tau_r*(1 - np.exp(-t/tau_r))))


def proj(t, Dr, tau_r, tau, v0=1.0):
    """P(t) for propulsion v0 (see module docstring), on an array of lags."""
    h = min(tau, tau_r)/50
    w = np.arange(-20*tau, np.max(t) + h, h)
    c = corr(w, Dr, tau_r)
    g = np.empty_like(w)  # velocity along e(0): exponential filter of C
    g[0] = c[0]
    a = np.exp(-h/tau)
    for i in range(1, len(w)):
        g[i] = a*g[i - 1] + (1 - a)*c[i]
    pos = w >= 0
    cum = np.concatenate([[0], np.cumsum((g[pos][1:] + g[pos][:-1])/2*h)])
    return v0*np.interp(t, w[pos], cum)


def fit(lags, P, C, w, exp):
    """Dr from C (weighted least squares, tau_r fixed), then v0 from P (linear)."""
    Dr = minimize_scalar(lambda D: (w*(C - corr(lags, D, exp["tau_r"]))**2).sum(),
                         bounds=(1e-3, 100), method="bounded").x
    p1 = proj(lags, Dr, exp["tau_r"], exp["tau"])
    v0 = (w*p1*P).sum()/(w*p1*p1).sum()
    return Dr, v0


def analyse(name):
    global DT
    run = RAW / name
    d = get_details(name)
    exp = expected(run)
    DT = exp["dt"]
    print(f"\n{name}\n  expected (from the LAMMPS input): v0 = {exp['v0']:.3f} sigma/s, Dr = {exp['Dr']:.3f} rad^2/s"
          f"   [parameters: cap_pe = {d['cap_pe']:.3f}]   tau = {exp['tau']:.3f} s, tau_r = {exp['tau_r']:.3f} s")
    ts, pos, theta, types = load(run)
    clear, ip = clearance(pos, types, exp)
    S = samples(ts, pos, theta, clear, ip, exp["P"])
    if len(S) == 0:
        print("  no free stretches")
        return
    blocks, lagsteps = S[:, 0].astype(int), S[:, 1]
    ul = np.unique(lagsteps)
    nb = blocks.max() + 1
    # per block and lag: sums, for the bootstrap
    li = np.searchsorted(ul, lagsteps)
    cnt = np.zeros((nb, len(ul)))
    sP = np.zeros_like(cnt)
    sC = np.zeros_like(cnt)
    np.add.at(cnt, (blocks, li), 1)
    np.add.at(sP, (blocks, li), S[:, 2])
    np.add.at(sC, (blocks, li), S[:, 3])
    lags = ul*DT  # the fits use every lag; table and plot use half-octave bins
    lbin = np.round(2*np.log2(ul)).astype(int)
    ub, bi = np.unique(lbin, return_inverse=True)

    def stats(idx):
        n = cnt[idx].sum(0)
        return n, sP[idx].sum(0)/n, sC[idx].sum(0)/n

    n, Pm, Cm = stats(np.arange(nb))
    Dr, v0 = fit(lags, Pm, Cm, n, exp)
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(N_BOOT):
        nb_, Pb, Cb = stats(rng.integers(nb, size=nb))
        good = nb_ > 0
        boot.append(fit(lags[good], Pb[good], Cb[good], nb_[good], exp))
    boot = np.array(boot)
    eDr, ev0 = boot.std(0)
    used = len(np.unique(S[:, 0]))
    print(f"  free samples: {len(S)} from {used}/{nb} blocks, lags {lags.min():.3f}-{lags.max():.3f} s")
    print(f"  measured: v0 = {v0:.3f} ± {ev0:.3f} sigma/s   ({v0/exp['v0']:.3f} x expected)" if exp["v0"] > 0 else
          f"  measured: v0 = {v0:.3f} ± {ev0:.3f} sigma/s   (no propulsion expected)")
    print(f"            Dr = {Dr:.3f} ± {eDr:.3f} rad^2/s ({Dr/exp['Dr']:.3f} x expected)")
    def binned(n, P, C):
        nB = np.bincount(bi, n, len(ub))
        return (nB, np.bincount(bi, n*lags, len(ub))/nB, np.bincount(bi, n*P, len(ub))/nB,
                np.bincount(bi, n*C, len(ub))/nB)

    nB, tB, PB, CB = binned(n, Pm, Cm)
    show = nB >= 20
    print(f"  {'lag[s]':>8} {'n':>7} {'P/t':>7} {'model':>7} {'C':>7} {'model':>7}   (model = expected values)")
    for t, nn, p, c in zip(tB[show], nB[show], PB[show], CB[show]):
        print(f"  {t:8.4f} {int(nn):7d} {p/t:7.3f} {proj(np.array([t]), exp['Dr'], exp['tau_r'], exp['tau'], exp['v0'])[0]/t:7.3f}"
              f" {c:7.3f} {corr(t, exp['Dr'], exp['tau_r']):7.3f}")

    # plot
    tt = np.logspace(np.log10(tB[show].min()) - .2, np.log10(tB[show].max()) + .1, 200)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    bootP = []
    bootC = []
    for _ in range(N_BOOT):
        nb_, Pb, Cb = stats(rng.integers(nb, size=nb))
        with np.errstate(invalid="ignore"):
            _, tb, pb, cb = binned(np.nan_to_num(nb_), np.nan_to_num(Pb), np.nan_to_num(Cb))
        bootP.append(pb/tb)
        bootC.append(cb)
    eP, eC = np.nanstd(bootP, 0)[show], np.nanstd(bootC, 0)[show]
    ax[0].errorbar(tB[show], PB[show]/tB[show], eP, fmt="o", c="k", label="free stretches")
    ax[0].plot(tt, proj(tt, exp["Dr"], exp["tau_r"], exp["tau"], exp["v0"])/tt, "C0--", label="expected")
    ax[0].plot(tt, proj(tt, Dr, exp["tau_r"], exp["tau"], v0)/tt, "C3-", label="fit")
    ax[0].set_ylabel(r"$\langle\Delta r\cdot e_0\rangle/t\ [\sigma/s]$")
    ax[1].errorbar(tB[show], CB[show], eC, fmt="o", c="k")
    ax[1].plot(tt, corr(tt, exp["Dr"], exp["tau_r"]), "C0--")
    ax[1].plot(tt, corr(tt, Dr, exp["tau_r"]), "C3-")
    ax[1].set_ylabel(r"$\langle\cos\Delta\theta\rangle$")
    for a in ax:
        a.set_xscale("log")
        a.set_xlabel(r"$t\ [s]$")
    ax[0].legend()
    ax[0].set_title(rf"$v_0$: expected {exp['v0']:.2f}, measured {v0:.2f}$\pm${ev0:.2f}")
    ax[1].set_title(rf"$D_r$: expected {exp['Dr']:.2f}, measured {Dr:.2f}$\pm${eDr:.2f}")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    names = sys.argv[1:] or sorted(p.name for p in RAW.glob("mar_*_cpp*") if list(p.glob("*_msd.lammpstrj")))
    for name in names:
        analyse(name)
