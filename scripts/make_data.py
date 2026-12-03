"""Generate all simulation data used in Figs. 3 and 4 (and the text).

Usage
-----
  python scripts/make_data.py all            # everything (~15-20 min on a laptop)
  python scripts/make_data.py cortex         # Fig. 3(a)-(c): fixed bath vs fuel-limited, T=3000
  python scripts/make_data.py sweeps         # Fig. 3(d)-(e): foci vs chi*eps0 and vs l_c, T=3000
  python scripts/make_data.py hopf           # Fig. 3(f): traveling waves (slow fuel)
  python scripts/make_data.py channel        # Fig. 4: spontaneous flow with fuel feedback
  add --quick to shorten all runs (for testing; numbers will differ from the paper)
"""
import argparse, time, json
import numpy as np
import _path
from _path import DATA
from fuelgel import cortex1d, channel, analysis

LC0 = np.sqrt(10.0)

def run_cortex(quick):
    T = 300.0 if quick else 3000.0
    for name, ce, bath in [("cortex_bath", 0.0, True), ("cortex_fuel", 0.7, False)]:
        p = cortex1d.CortexParams.from_groups(2.0, ce, LC0, rs=2.0, fixed_bath=bath)
        t0 = time.time(); r = cortex1d.simulate(p, T=T, dt=5e-3, nsave=400)
        cortex1d.save(r, f"{DATA}/{name}.npz")
        print(f"{name}: foci={analysis.count_foci(r['rho'][-1])}, rho_max={r['rho'][-1].max():.2f}, "
              f"c_min={r['c'][-1].min():.3f}  ({time.time()-t0:.0f}s)")

def run_sweeps(quick):
    T = 300.0 if quick else 3000.0      # the paper counts foci at t = 3000
    rows = []
    for ce in [0.0, 0.3, 0.45, 0.55, 0.7, 0.9]:
        p = cortex1d.CortexParams.from_groups(2.0, ce, LC0, rs=2.0, fixed_bath=(ce == 0))
        r = cortex1d.simulate(p, T=T, dt=5e-3, nsave=10)
        n = analysis.count_foci(r['rho'][-1]); rows.append(("ce", ce, LC0, n)); print("ce", ce, "foci", n, flush=True)
    for lc in [1.5, 2.0, 2.5, 4.5, 6.0, 12.0]:
        p = cortex1d.CortexParams.from_groups(2.0, 0.7, lc, rs=2.0)
        r = cortex1d.simulate(p, T=T, dt=5e-3, nsave=10)
        n = analysis.count_foci(r['rho'][-1]); rows.append(("lc", 0.7, lc, n)); print("lc", lc, "foci", n, flush=True)
    rows.append(("lc", 0.7, LC0, [x for x in rows if x[0] == "ce" and x[1] == 0.7][0][3]))
    with open(f"{DATA}/sweeps.csv", "w") as fh:
        fh.write("kind,chi_eps0,l_c,foci\n")
        for k, ce, lc, n in rows: fh.write(f"{k},{ce},{lc},{n}\n")

def run_hopf(quick):
    T = 200.0 if quick else 500.0
    p = cortex1d.CortexParams(Pe=3.5, chi=0.8, R=0.5, mu=0.5, D=0.2, ks=0.25, Omega=0.0, rs=0.5)
    r = cortex1d.simulate(p, T=T, dt=4e-3, nsave=1000)
    cortex1d.save(r, f"{DATA}/cortex_hopf.npz")
    m = r['t'] >= 0.7 * T
    print("hopf: omega =", round(analysis.dominant_angular_frequency(r['t'][m], r['rho'][m][:, 40]), 3))

def run_channel(quick):
    ac = channel.A_CRIT; chi, Om, D = 0.8, 0.5, 10.0
    epsl = np.array([0.02, 0.05, 0.1, 0.15, 0.2, 0.3])
    out = {"epsl": epsl}
    for key, d0, om in [("bath", 1.0, 0.0), ("100.0", 100.0, Om), ("10.0", 10.0, Om), ("1.0", 1.0, Om)]:
        A = []
        for e in epsl:
            T = (10.0 if quick else 40.0) if e < 0.06 else (6.0 if quick else 15.0)
            A.append(abs(channel.simulate(ac * (1 + e), chi, om, D, d0, T=T)['A'][-1]))
        out["A_" + key] = np.array(A); print("channel", key, np.round(A, 3), flush=True)
    d0s = np.logspace(-0.5, 3, 12); P, Asup, cmin = [], [], []
    for d0 in d0s:
        r = channel.simulate(ac * 1.1, chi, Om, D, d0, T=10.0 if quick else 25.0)
        P.append(r['P']); Asup.append(abs(r['A'][-1])); cmin.append(r['c'].min())
    rb = channel.simulate(ac * 1.1, chi, 0.0, D, 1.0, T=10.0 if quick else 25.0)
    pr = channel.simulate(ac * 1.2, chi, Om, D, 10.0, T=15.0)
    pb = channel.simulate(ac * 1.2, chi, 0.0, D, 10.0, T=15.0)
    out.update(d0s=d0s, P=np.array(P), Asup=np.array(Asup), cmin=np.array(cmin), Pbath=rb['P'],
               y=pr['y'], th=pr['theta'], u=pr['u'], c=pr['c'], thb=pb['theta'], ub=pb['u'])
    np.savez_compressed(f"{DATA}/channel.npz", **out)
    print("channel data saved")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["all", "cortex", "sweeps", "hopf", "channel"])
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    jobs = {"cortex": run_cortex, "sweeps": run_sweeps, "hopf": run_hopf, "channel": run_channel}
    for name in (jobs if a.what == "all" else [a.what]):
        print(f"== {name} ==", flush=True); jobs[name](a.quick)
