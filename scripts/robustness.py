"""Robustness of arrested coarsening (referee request): work term on, saturation
function, kinetic exponents, seeds, domain size. Each run: Pe=2, l_c=sqrt(10), T=3000.
Writes data/robustness.csv and data/robust_<name>.npz.
  python scripts/robustness.py            # all variants (~30 min)
  python scripts/robustness.py rs1 rs4    # selected variants
"""
import sys, time, numpy as np
import _path
from _path import DATA
from fuelgel import cortex1d, analysis
LC0 = np.sqrt(10.0)
V = [
 ("baseline",        0.7, {}, {}),
 ("bath",            0.0, dict(fixed_bath=True), {}),
 ("Omega0.5",        0.7, dict(Omega=0.5), {}),
 ("Omega2",          0.7, dict(Omega=2.0), {}),
 ("rs1",             0.7, dict(rs=1.0), {}),
 ("rs1_bath",        0.0, dict(rs=1.0, fixed_bath=True), {}),
 ("rs4",             0.7, dict(rs=4.0), {}),
 ("rs4_bath",        0.0, dict(rs=4.0, fixed_bath=True), {}),
 ("algebraic",       0.7, dict(fform="algebraic"), {}),
 ("algebraic_bath",  0.0, dict(fform="algebraic", fixed_bath=True), {}),
 ("chi0.5_mu0.5",    0.7, dict(chi=0.5, mu=0.5), {}),
 ("chi0.95_mu0.2",   0.7, dict(chi=0.95, mu=0.2), {}),
 ("seed2",           0.7, {}, dict(seed=2)),
 ("seed2_bath",      0.0, dict(fixed_bath=True), dict(seed=2)),
 ("seed3",           0.7, {}, dict(seed=3)),
 ("seed3_bath",      0.0, dict(fixed_bath=True), dict(seed=3)),
 ("L200",            0.7, {}, dict(L=200.0, N=512)),
 ("L200_bath",       0.0, dict(fixed_bath=True), dict(L=200.0, N=512)),
]
if __name__ == "__main__":
    only = sys.argv[1:]
    fn = f"{DATA}/robustness.csv"
    for name, ce, kw, skw in V:
        if only and name not in only: continue
        p = cortex1d.CortexParams.from_groups(2.0, ce, LC0, **kw)
        t0 = time.time()
        r = cortex1d.simulate(p, T=3000.0, dt=5e-3, nsave=60, **skw)
        L = skw.get("L", 100.0); nf = analysis.foci_vs_time(r["rho"])
        np.savez_compressed(f"{DATA}/robust_{name}.npz", x=r["x"], t=r["t"], rho=r["rho"], c=r["c"], foci=nf)
        line = f"{name},{ce},{L},{nf[-1]},{L/max(nf[-1],1):.2f},{r['rho'][-1].max():.3f},{r['c'][-1].min():.4f},{nf[20]}"
        with open(fn, "a") as fh: fh.write(line + "\n")
        print(line, f"({time.time()-t0:.0f}s)", flush=True)
