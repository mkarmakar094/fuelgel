"""Fig. 2: linear theory - dispersion, stability diagrams, exact neutral curve.
Pure linear algebra (no simulation data needed). Edit the parameters below to explore.
"""
import numpy as np, matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import _path
from _path import FIGS, DATA
from fuelgel import linear
from fuelgel.plotting import set_style, C, lab
set_style()

PE_A = 2.0            # panel (a) and (c)
LC0 = np.sqrt(10.0)   # panel (a) and (b)
CE_LIST = [0.0, 0.3, 0.5, 0.7]
k = np.linspace(1e-3, 1.3, 600); kk = np.linspace(1e-3, 3, 700)

def regime(Pe, ce, lc):
    s = linear.growth(kk, Pe, ce, lc).real
    return 0 if s.max() <= 1e-7 else (2 if (s[0] > 0 or s[1] > 0) else 1)

fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.25), gridspec_kw=dict(wspace=0.42))
ax = axs[0]
for i, ce in enumerate(CE_LIST):
    ax.plot(k, linear.growth(k, PE_A, ce, LC0).real, color=C[i], ls=['-', '--', '-.', ':'][i],
            label=fr'$\chi\varepsilon_0={ce}$')
ax.axhline(0, color='k', lw=0.5); ax.set_ylim(-0.05, 0.2); ax.set_xlim(0, 1.3)
ax.set_xlabel(r'wavenumber $k\ell_h$'); ax.set_ylabel(r'growth rate $\mathrm{Re}\,s\;\;[D_\rho/\ell_h^2]$')
ax.legend(loc='upper right', handlelength=1.4)
be = linear.band_edges(PE_A, 0.7, LC0)
ax.fill_between(np.linspace(0, be[0], 50), -0.05, 0, color='0.92', zorder=0)
ax.text(0.03, -0.035, 'screened', fontsize=6.3, color='0.35'); lab(ax, '(a)')

cm = ListedColormap(['#f2f3f4', '#fde2c8', '#c9daf0'])
ax = axs[1]; Pes = np.linspace(1.0, 4.0, 90); ces = np.linspace(0, 1.2, 90)
M = np.array([[regime(P, c, LC0) for P in Pes] for c in ces])
ax.pcolormesh(Pes, ces, M, cmap=cm, shading='auto', vmin=0, vmax=2, rasterized=True)
ax.plot(Pes, 1 - 1 / Pes, 'k--', lw=0.9, label=r'$\chi\varepsilon_0=1-\mathrm{Pe}_a^{-1}$')
cl = np.linspace(0, 1.2, 200)
ax.plot([linear.neutral_curve(c, LC0) for c in cl], cl, color=C[1], lw=1.3, label=r'exact $\mathrm{Pe}_c(\chi\varepsilon_0)$')
ax.set_xlim(1, 4); ax.set_ylim(0, 1.2)
ax.set_xlabel(r'active Péclet number $\mathrm{Pe}_a$'); ax.set_ylabel(r'metabolic coupling $\chi\varepsilon_0$')
ax.text(1.12, 1.0, 'stable', fontsize=7); ax.text(2.45, 0.78, 'finite-$k$\n(screened)', fontsize=7, ha='center')
ax.text(3.0, 0.12, 'long-wave collapse', fontsize=7, ha='center')
ax.legend(loc='upper right', fontsize=5.8, handlelength=1.5); lab(ax, '(b)')

ax = axs[2]; lcs = np.linspace(0.5, 8, 90)
M2 = np.array([[regime(PE_A, c, l) for l in lcs] for c in ces])
ax.pcolormesh(lcs, ces, M2, cmap=cm, shading='auto', vmin=0, vmax=2, rasterized=True)
lg = np.linspace(0.5, 8, 300); cl = np.linspace(0.5, 1.2, 400)
bd = [next((c for c in cl if linear.neutral_curve(c, l) > PE_A), np.nan) for l in lg]
ax.plot(lg, bd, color=C[1], lw=1.3); ax.axhline(1 - 1 / PE_A, color='k', ls='--', lw=0.9)
try:   # simulation markers from make_data.py sweeps
    rows = np.genfromtxt(f'{DATA}/sweeps.csv', delimiter=',', names=True, dtype=None, encoding=None)
    for r in rows:
        if r['kind'] == 'lc':
            ax.plot(r['l_c'], 0.7, 'o' if r['foci'] > 0 else 'x', color='k', ms=3.5,
                    mfc='k' if r['foci'] > 0 else 'white')
except OSError:
    print('note: data/sweeps.csv not found; panel (c) drawn without simulation markers')
ax.set_xlim(0.5, 8); ax.set_ylim(0, 1.2)
ax.set_xlabel(r'fuel screening length $\ell_c/\ell_h$'); ax.set_ylabel(r'$\chi\varepsilon_0$')
ax.text(1.0, 1.05, 'stable', fontsize=7); ax.text(5.2, 0.92, 'finite-$k$', fontsize=7)
ax.text(4.5, 0.2, 'long-wave', fontsize=7); lab(ax, '(c)')
fig.savefig(f'{FIGS}/fig2.pdf', bbox_inches='tight'); print('saved figs/fig2.pdf')
