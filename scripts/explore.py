"""Explore the model for your own parameters.

Examples
--------
  # linear theory for one parameter set (regime, exact threshold, band, fastest mode) + plot of s(k)
  python scripts/explore.py linear --Pe 2 --ce 0.7 --lc 3.16

  # stability diagram in the (Pe, chi*eps0) plane at fixed l_c, or (l_c, chi*eps0) at fixed Pe
  python scripts/explore.py phase --mode Pe-ce --fixed 3.16
  python scripts/explore.py phase --mode lc-ce --fixed 2.0

  # nonlinear 1D simulation + kymograph (set --bath for the fixed-bath model)
  python scripts/explore.py simulate --Pe 2 --ce 0.7 --lc 3.16 --T 1000
  python scripts/explore.py simulate --Pe 3.5 --chi 0.8 --R 0.5 --mu 0.5 --D 0.2 --ks 0.25 --rs 0.5 --T 500

  # Hopf threshold for slow fuel
  python scripts/explore.py hopf --D 0.2 --d0 0.5 --chi 0.8 --Omega 0

  # spontaneous-flow channel vs amplitude equation
  python scripts/explore.py channel --eps 0.2 --d0 10 --Omega 0.5 --D 10
Outputs go to explore_out/.
"""
import argparse, os, json
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import _path
from _path import ROOT
from fuelgel import linear, cortex1d, channel, analysis
from fuelgel.plotting import set_style
set_style()
OUT = os.path.join(ROOT, "explore_out"); os.makedirs(OUT, exist_ok=True)

def cmd_linear(a):
    sm = linear.summary(a.Pe, a.ce, a.lc, a.chi, a.mu, a.D, a.Omega)
    for k_, v in sm.items(): print(f"{k_:>20s}: {v}")
    k = np.linspace(1e-4, a.kmax, 1500); s = linear.growth(k, a.Pe, a.ce, a.lc, a.chi, a.mu, a.D, a.Omega)
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    ax.plot(k, s.real, label=r'Re $s$'); ax.plot(k, np.abs(s.imag), '--', label=r'$|$Im $s|$')
    if a.Omega == 0:
        ax.plot(k, linear.adiabatic_growth(k, a.Pe, a.ce, a.lc), ':', label=r'$k^2[F(k)-1]$')
    ax.axhline(0, color='k', lw=0.5); ax.set_xlabel(r'$k\ell_h$'); ax.set_ylabel('growth rate'); ax.legend()
    ax.set_title(f"Pe={a.Pe}, ce={a.ce}, lc={a.lc}: {sm['regime']}", fontsize=7)
    fn = f"{OUT}/dispersion_Pe{a.Pe}_ce{a.ce}_lc{a.lc}.pdf"; fig.savefig(fn, bbox_inches='tight'); print("saved", fn)

def cmd_phase(a):
    ys = np.linspace(0, 1.2, a.n)
    xs = np.linspace(1, 4, a.n) if a.mode == "Pe-ce" else np.linspace(0.5, 8, a.n)
    M = linear.phase_diagram(xs, ys, a.mode, a.fixed)
    from matplotlib.colors import ListedColormap
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    ax.pcolormesh(xs, ys, M, cmap=ListedColormap(['#f2f3f4', '#fde2c8', '#c9daf0', '#d5f5e3']), vmin=0, vmax=3, shading='auto')
    if a.mode == "Pe-ce":
        cl = np.linspace(0, 1.2, 200); ax.plot([linear.neutral_curve(c, a.fixed) for c in cl], cl, 'r', label='exact Pe_c')
        ax.plot(xs, 1 - 1 / xs, 'k--', label='1-1/Pe'); ax.set_xlabel('Pe_a'); ax.set_xlim(1, 4)
    else:
        ax.axhline(1 - 1 / a.fixed, color='k', ls='--', label='1-1/Pe'); ax.set_xlabel('l_c / l_h')
    ax.set_ylabel('chi*eps0'); ax.legend(fontsize=6); ax.set_title('gray stable | orange finite-k | blue long-wave', fontsize=6)
    fn = f"{OUT}/phase_{a.mode}_{a.fixed}.pdf"; fig.savefig(fn, bbox_inches='tight'); print("saved", fn)

def cmd_simulate(a):
    if a.R is not None:
        p = cortex1d.CortexParams(Pe=a.Pe, chi=a.chi, R=a.R, mu=a.mu, D=a.D, ks=a.ks, Omega=a.Omega, rs=a.rs)
    else:
        p = cortex1d.CortexParams.from_groups(a.Pe, a.ce, a.lc, a.chi, a.mu, a.D, a.Omega, a.rs, fixed_bath=a.bath)
    print("parameters:", p)
    r = cortex1d.simulate(p, L=a.L, N=a.N, T=a.T, dt=a.dt, nsave=a.nsave, seed=a.seed, progress=True)
    tag = f"Pe{a.Pe}_ce{a.ce}_lc{a.lc}" if a.R is None else f"Pe{a.Pe}_R{a.R}_ks{a.ks}_D{a.D}"
    cortex1d.save(r, f"{OUT}/sim_{tag}.npz")
    nf = analysis.foci_vs_time(r['rho'])
    print(f"final: foci={nf[-1]}, rho_max={r['rho'][-1].max():.3f}, c_min={r['c'][-1].min():.3f}")
    fig, axs = plt.subplots(1, 3, figsize=(7, 2.3), gridspec_kw=dict(wspace=0.45))
    im = axs[0].pcolormesh(r['x'], r['t'], r['rho'], cmap='magma', shading='auto', rasterized=True)
    fig.colorbar(im, ax=axs[0]); axs[0].set_xlabel('x'); axs[0].set_ylabel('t'); axs[0].set_title('rho(x,t)', fontsize=7)
    axs[1].plot(r['x'], r['rho'][-1], label='rho'); ax2 = axs[1].twinx(); ax2.plot(r['x'], r['c'][-1], 'g', lw=0.8)
    axs[1].set_xlabel('x'); axs[1].set_title('final rho (blue), c (green)', fontsize=7)
    axs[2].plot(r['t'], nf); axs[2].set_xlabel('t'); axs[2].set_ylabel('foci')
    fn = f"{OUT}/sim_{tag}.pdf"; fig.savefig(fn, bbox_inches='tight'); print("saved", fn)

def cmd_hopf(a):
    PeH, kH = linear.hopf_threshold(a.D, a.d0, a.chi, a.Omega)
    print(f"Pe_H = {PeH:.4f}, k_H = {kH:.4f}  (also check that no stationary mode is unstable first)")

def cmd_channel(a):
    ac = channel.A_CRIT; aa = ac * (1 + a.eps)
    r = channel.simulate(aa, a.chi, a.Omega, a.D, a.d0, T=a.T)
    th = channel.amplitude_theory(aa, a.chi, a.Omega, a.D, a.d0)
    print(f"A_sat^2 simulation = {r['A'][-1]**2:.4e},  amplitude equation = {th:.4e},  Phi = {channel.Phi(aa, a.chi, a.Omega, a.D, a.d0):.3f}")
    print(f"<r_w> = {r['rw_mean']:.4e},  (Omega/2a) P = {a.Omega/(2*aa)*r['P']:.4e}   (exact identity)")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    def common(p, sim=False):
        p.add_argument("--Pe", type=float, default=2.0); p.add_argument("--ce", type=float, default=0.7)
        p.add_argument("--lc", type=float, default=np.sqrt(10)); p.add_argument("--chi", type=float, default=0.8)
        p.add_argument("--mu", type=float, default=0.5); p.add_argument("--D", type=float, default=1000.0)
        p.add_argument("--Omega", type=float, default=0.0)
    p = sub.add_parser("linear"); common(p); p.add_argument("--kmax", type=float, default=1.5)
    p = sub.add_parser("phase"); p.add_argument("--mode", choices=["Pe-ce", "lc-ce"], default="Pe-ce")
    p.add_argument("--fixed", type=float, default=np.sqrt(10)); p.add_argument("--n", type=int, default=60)
    p = sub.add_parser("simulate"); common(p)
    for nm, df in [("--R", None), ("--ks", None)]: p.add_argument(nm, type=float, default=df)
    p.add_argument("--rs", type=float, default=2.0); p.add_argument("--bath", action="store_true")
    p.add_argument("--L", type=float, default=100.0); p.add_argument("--N", type=int, default=256)
    p.add_argument("--T", type=float, default=1000.0); p.add_argument("--dt", type=float, default=5e-3)
    p.add_argument("--nsave", type=int, default=400); p.add_argument("--seed", type=int, default=1)
    p = sub.add_parser("hopf"); p.add_argument("--D", type=float, default=0.2); p.add_argument("--d0", type=float, default=0.5)
    p.add_argument("--chi", type=float, default=0.8); p.add_argument("--Omega", type=float, default=0.0)
    p = sub.add_parser("channel"); p.add_argument("--eps", type=float, default=0.2); p.add_argument("--d0", type=float, default=10.0)
    p.add_argument("--Omega", type=float, default=0.5); p.add_argument("--D", type=float, default=10.0)
    p.add_argument("--chi", type=float, default=0.8); p.add_argument("--T", type=float, default=15.0)
    a = ap.parse_args()
    {"linear": cmd_linear, "phase": cmd_phase, "simulate": cmd_simulate, "hopf": cmd_hopf, "channel": cmd_channel}[a.cmd](a)
