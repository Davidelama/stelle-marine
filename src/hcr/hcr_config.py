"""
Settings of the hcr optimisation (see README.md). Lengths in bead diameters, as in stelle/jobber.py.
"""
import numpy as np

sigma = 15  # bead diameter in mm, only used to write the parameters below

# ---------------------------------------------------------------- system (fixed during the optimisation)
gamma = 100
BASE_DETAILS = {
    "n_beads": 11, "n_mol": 1, "functionality": 3,
    "r_core": 20/(2*sigma), "peclet": 35/sigma, "r_conf": 150.0/sigma, "r_bond": 17/sigma, "r_cbond": (10 - 1.5)/sigma,
    "r_int": 0, "d_pass": 0.07, "r_pass": 5/sigma, "Dt_pass": 0.015, "gam_pass": 30,
    # type 4 (passive) friction: values of the reference run, the ones in SPACE are overwritten by the optimiser
    "kn_pass": 1e5, "en_pass": 50.0, "kt_pass": 1e6, "et_pass": 0.1, "mu_pass": 0.5,
    "kr_pass": 1e5, "er_pass": 50.0, "mr_pass": 0.5,
    "cap_pe": 0, "core_pe": 0, "seed_start": 1, "ghost": 0,
    "brownian": 0, "Dr": 0.8, "Dt": 0.01, "gamma": gamma, "contact": 1, "rolling": 1,
    "epsattr": 0, "rcutattr": 1.5, "epsattra": 0, "rcutattra": 3,
}
DT = min(0.001, 0.01/gamma)  # timestep, as in jobber.py

# ---------------------------------------------------------------- search space
# name: (low, high, log scale). Remove a line to keep that parameter fixed at its BASE_DETAILS value.
SPACE = {
    "kn_pass": (1e4, 1e6, True),
    "en_pass": (1.0, 500.0, True),
    "kt_pass": (1e4, 3e6, True),
    "et_pass": (0.01, 10.0, True),
    "mu_pass": (0.05, 10.0, True),
    "kr_pass": (1e3, 1e6, True),
    "er_pass": (1.0, 500.0, True),
    "mr_pass": (0.05, 10.0, True),
}

# ---------------------------------------------------------------- run lengths (timesteps)
# In production runs hcr decorrelates in ~3e6 steps and has no visible initial transient.
BASE_STEPS = 100_000        # steps of the base run after confinement + thermalisation (only to write the restart)
BURN_STEPS = 2_000_000      # steps after the restart that are discarded (system adapts to the new friction)
MEASURE_STEPS = 10_000_000  # steps over which hcr is averaged
DUMP_STEPS = 250_000        # one frame every DUMP_STEPS
BLOCK_STEPS = 2_500_000     # block length for the error estimate (~ decorrelation time)

# ---------------------------------------------------------------- optimiser
STUDY = "hcr_n011_f003_pass"     # results in data/01_raw/hcr/STUDY and data/03_analyzed/hcr/STUDY
N_WORKERS = 4               # LAMMPS runs at the same time (one core each)
N_REP = 4                   # independent replicas (seeds) per parameter set
N_INIT = 12                 # space-filling points before the Gaussian process takes over (+ the reference point)
N_TRIALS = 100               # total parameter sets to evaluate (including N_INIT)
TIMEOUT = 3600              # seconds before a LAMMPS run is killed (counts as failed)

# ---------------------------------------------------------------- validation of the best candidates
VALIDATE_TOP = 3            # candidates with the highest predicted hcr
VALIDATE_REP = 4            # replicas each
VALIDATE_MEASURE_STEPS = 40_000_000
