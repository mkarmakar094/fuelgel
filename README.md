# fuelgel: Fuel-limited active gels

Code accompanying **M. Karmakar, "Fuel-limited active gels: Finite ATP supply screens contractile collapse and bounds the cost of active flow"**. It reproduces every analytical result, number and figure in the manuscript, and lets you explore other parameters.

## Install

```bash
python -m venv venv && source venv/bin/activate      # optional
pip install -r requirements.txt                      # numpy, scipy, matplotlib, sympy
pip install -e .                                     # optional: makes `import fuelgel` work anywhere
```
The scripts in `scripts/` work without installing, because they add the repository root to the Python path.

## Reproduce the paper

```bash
python scripts/verify_all.py               # symbolic + linear checks (seconds)
python scripts/make_data.py all            # all simulations (~15-20 min on a laptop)
python scripts/verify_all.py --data        # checks every quoted simulation number
python scripts/fig1_schematic.py           # -> figs/fig1.pdf
python scripts/fig2_linear.py              # -> figs/fig2.pdf (pure linear theory)
python scripts/fig3_nonlinear.py           # -> figs/fig3.pdf (needs data: cortex, sweeps, hopf)
python scripts/fig4_channel.py             # -> figs/fig4.pdf (needs data: channel)
python scripts/fig5_regimes.py             # -> figs/fig5.pdf (PRX Life version only)
```
Individual data sets: `python scripts/make_data.py cortex|sweeps|hopf|channel`. Add `--quick` for a fast test with shorter runs (numbers then differ from the paper).

## Explore other parameters

```bash
python scripts/explore.py linear   --Pe 2 --ce 0.7 --lc 3.16          # regime, exact Pe_c, band, s(k) plot
python scripts/explore.py phase    --mode Pe-ce --fixed 3.16          # stability diagram
python scripts/explore.py simulate --Pe 2 --ce 0.7 --lc 3.16 --T 1000 # 1D simulation + kymograph
python scripts/explore.py simulate --Pe 2 --ce 0 --lc 3.16 --bath     # fixed-bath reference
python scripts/explore.py hopf     --D 0.2 --d0 0.5                   # oscillatory threshold
python scripts/explore.py channel  --eps 0.2 --d0 10 --Omega 0.5      # channel vs amplitude equation
```
Outputs go to `explore_out/`. The `tutorial.ipynb` notebook walks through the same steps interactively.

## Package layout

| module | content | manuscript |
|---|---|---|
| `fuelgel/linear.py` | Jacobian, growth rates, adiabatic form `k^2[F(k)-1]`, exact neutral curve, band edges, Hopf threshold, regime classification, phase diagrams | Sec. III, Apps. C-E |
| `fuelgel/cortex1d.py` | pseudo-spectral IMEX solver of the reduced 1D model | Eqs. (11), Sec. IV, App. G |
| `fuelgel/channel.py` | channel solver, amplitude equation, `Lambda`, `Phi` | Eqs. (19)-(21), Sec. V, App. F |
| `fuelgel/analysis.py` | foci counting, dominant frequency | |
| `fuelgel/experiments.py` | rate criterion `r_c > (Pe-1) k_s`, screening length in physical units | PRX Life version, Sec. VI |

## Parameters and symbols

All quantities are dimensionless: lengths in `l_h = sqrt(eta/Gamma)`, times in `l_h^2/D_rho`, densities in `rho_0` and `c_0`.

| symbol | code | meaning |
|---|---|---|
| Pe_a | `Pe` | active Peclet number (contractile drive / diffusion) |
| chi | `chi` | log-sensitivity of active stress to fuel, g'(1) (`chi=0`: fixed bath) |
| mu | `mu` | log-sensitivity of consumption to fuel, m'(1) |
| R | `R` | basal consumption rate |
| k_s | `ks` | fuel supply (regeneration) rate |
| D | `D` | fuel/motor diffusivity ratio D_c/D_rho |
| Omega | `Omega` | work number (work-dependent consumption); 0 in the 1D simulations of the paper |
| r_s | `rs` | saturation scale of the tension f(rho) |
| d_0 | `ks + R*mu` | fuel relaxation rate |
| chi*eps_0 | `ce` | metabolic coupling = chi R/d_0 |
| l_c | `lc` | fuel screening length sqrt(D/d_0) |

`linear.params_from_groups(ce, lc, chi, mu, D)` converts the controlling groups (chi*eps_0, l_c) into (R, k_s, c_s), as in App. G. Constraint: k_s > 0 requires ce < chi/mu.

**Regimes** (stationary, Omega = 0): long-wave collapse if `ce < 1 - 1/Pe`; screened finite-k instability if `ce > 1 - 1/Pe` and `Pe > Pe_c(ce, lc)`; stable if `Pe < Pe_c`. Use `linear.classify(...)` for any parameters, including Omega != 0 and turnover `kappa`.

## Numerical notes
* 1D cortex: periodic, N=256, L=100, dt = 4e-3 to 5e-3 (the active term is explicit: keep dt*Pe*max(f g) small). Results are deterministic for a given `seed`.
* Coarsening in the fixed bath proceeds through discrete merger events. The number of foci at a *fixed time* is therefore sensitive to tiny numerical differences near a merger. For example, the fixed bath has 5 foci at t=2000 and 4 after t~2040. Near the long-wave threshold (ce = 0.55) slow coarsening continues between t=2000 (9 foci) and t=3000 (8 foci). Arrested states well above threshold (ce >= 0.7) are robust. The paper counts foci at t=3000.
* `cortex1d.simulate` always stores the final state at exactly t = T (as the last frame), in addition to `nsave` equally spaced frames.
* Channel: N=129 finite differences, backward-Euler diffusion, dt = 1e-3; run until A(t) is stationary (check `result['A']`).

## License / citation
Please cite the manuscript if you use this code.

## Added in the revision (Soft Matter, major revision)
* `fuelgel.linear.coupled_matrix / coupled_matrices / coupled_growth_map / splay_threshold`: full 3x3 density-fuel-director linear problem at arbitrary angle (Sec. VI, App. B).
* `scripts/fig5_coupled.py`: Fig. 5 (coupled stability).
* `scripts/robustness.py`: 18 runs for Table II (work term, saturation r_s and algebraic form `fform="algebraic"`, kinetic slopes, seeds, domain size).
* `scripts/verify_all.py` now also checks the coupled problem (26 checks).
