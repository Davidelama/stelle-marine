# hcr optimisation

Maximises the hull capture ratio (hcr, the fraction of passive type 4 particles inside the stars,
`stelle_analysis.hcr_func`) over the friction coefficients of the passive particles
(`kn_pass en_pass kt_pass et_pass mu_pass kr_pass er_pass mr_pass`), with short simulations.

```bash
cd src/hcr
python hcr_opt.py optimize   # run, or resume after an interruption
python hcr_opt.py report     # best parameters, GP length scales, plots
python hcr_opt.py validate   # longer runs of the best candidates and of the reference parameters
python hcr_video.py t12 v57 -r all   # videos of trial 12 and of every validation replica of trial 57
```

All settings (system, search space, run lengths, number of parallel runs) are in `hcr_config.py`.
Change `STUDY` when you change the system or the search space.

## How it works

1. **Base run** (once per study, `data/01_raw/hcr/STUDY/base`): the usual stelle template with the
   reference parameters runs confinement and thermalisation and writes `latest.restart`.
2. **Trials** (`data/01_raw/hcr/STUDY/trials`): each one restarts from that file with new type 4
   coefficients (the same template, run with `restart 1`). It discards `BURN_STEPS`, then averages hcr
   over `MEASURE_STEPS`, with error bars from blocks of `BLOCK_STEPS`. Each run uses one core, and
   `N_WORKERS` run at the same time. A crashed run (e.g. a stiffness too large for the timestep)
   counts as hcr = 0.
3. **Optimiser** (`gp.py`): the reference point and a Latin hypercube of `N_INIT` points, then
   Bayesian optimisation. A Gaussian process with the measured error of each trial models hcr, and
   each batch is chosen by expected improvement.
4. **Results** go to `data/03_analyzed/hcr/STUDY/results.csv` and `validate.csv`, with the plots
   `convergence.png` and `params.png` (hcr vs each parameter; dashed line = reference value).

## Notes

- hcr is small and noisy (about 0.03 ± 0.04 per frame in production runs, decorrelating in ~3e6 steps).
  With the defaults (1e7 measured steps) each trial has ~4 independent samples. So trust the
  "highest GP prediction" table more than the single best observed trial, and check the winner with
  `validate`.
- A run is ~30k steps/s on one core: one default trial takes ~7 min, so 60 trials on 4 cores take ~2 h.
- The GP length scales in `report` show which parameters matter. A parameter with a length scale
  of 2 or more barely changes hcr and can be dropped from `SPACE`. They are unreliable with
  fewer than ~3x as many trials as parameters.
