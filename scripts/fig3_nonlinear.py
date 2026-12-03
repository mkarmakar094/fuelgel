"""Fig. 3: nonlinear dynamics of the reduced 1D model (needs make_data.py cortex, sweeps, hopf)."""
import numpy as np, matplotlib.pyplot as plt
import _path
from _path import FIGS, DATA
from fuelgel import linear, analysis
from fuelgel.plotting import set_style, C, lab
set_style()
L = 100.0
fig = plt.figure(figsize=(7.0, 4.3)); gs = fig.add_gridspec(2, 3, wspace=0.62, hspace=0.55)

def kymo(ax, fn, title, vmax=None, tmin=None):
    d = np.load(f'{DATA}/{fn}'); x, t, R = d['x'], d['t'], d['rho']
    if tmin is not None:
        m = t >= tmin; t, R = t[m], R[m]
    im = ax.pcolormesh(x, t, R, cmap='magma', vmin=0 if vmax else None, vmax=vmax, shading='auto', rasterized=True)
    ax.set_xlabel(r'$x/\ell_h$'); ax.set_ylabel(r'$t\,D_\rho/\ell_h^2$'); ax.set_title(title, fontsize=7.5)
    return im, d

ax = fig.add_subplot(gs[0, 0]); im, db = kymo(ax, 'cortex_bath.npz', r'fixed bath ($\chi\varepsilon_0=0$)', 4); lab(ax, '(a)', -0.3)
ax = fig.add_subplot(gs[0, 1]); im, d = kymo(ax, 'cortex_fuel.npz', r'fuel-limited ($\chi\varepsilon_0=0.7$)', 4); lab(ax, '(b)', -0.3)
cb = fig.colorbar(im, ax=ax, pad=0.03, fraction=0.05); cb.set_label(r'$\rho/\rho_0$', fontsize=7); cb.ax.tick_params(labelsize=6)

ax = fig.add_subplot(gs[0, 2]); x = d['x']
ax.plot(x, db['rho'][-1], color='0.6', lw=0.9, label=r'$\rho$ (bath)')
ax.plot(x, d['rho'][-1], color=C[0], label=r'$\rho$ (fuel-limited)')
ax2 = ax.twinx(); ax2.plot(x, d['c'][-1], color=C[3], lw=1.0)
ax2.set_ylabel(r'$c/c_0$', color=C[3]); ax2.tick_params(axis='y', colors=C[3], labelsize=6.5)
cc = d['c'][-1]; ax2.set_ylim(cc.min() - 0.01, cc.max() + 0.3)
ax.set_xlabel(r'$x/\ell_h$'); ax.set_ylabel(r'$\rho/\rho_0$'); ax.set_xlim(0, L); ax.set_ylim(0, 17)
ax.legend(loc='upper left', fontsize=5.6, frameon=True, framealpha=1.0, edgecolor='none', ncol=2,
          columnspacing=0.8, handlelength=1.2)
ax.set_title(fr'final state, $t={d["t"][-1]:.0f}$', fontsize=7.5); lab(ax, '(c)', -0.3)

rows = np.genfromtxt(f'{DATA}/sweeps.csv', delimiter=',', names=True, dtype=None, encoding=None)
ax = fig.add_subplot(gs[1, 0])
ce = np.array([r['chi_eps0'] for r in rows if r['kind'] == 'ce']); n = np.array([r['foci'] for r in rows if r['kind'] == 'ce'])
o = np.argsort(ce); ax.plot(ce[o], n[o], 'o-', color=C[0], ms=4); ax.axvline(0.5, color='k', ls='--', lw=0.8)
k = np.linspace(1e-3, 2, 2000); s = linear.growth(k, 2.0, 0.7, np.sqrt(10)).real
ax.axhline(L * k[s.argmax()] / (2 * np.pi), color=C[1], ls=':', lw=1)
ax.text(0.02, 9.3, r'$L/\lambda^*$', color=C[1], fontsize=6.5)
ax.set_xlabel(r'$\chi\varepsilon_0$'); ax.set_ylabel(r'foci at $t=3000$'); ax.set_ylim(0, 11)
ax.text(0.52, 1.0, r'$1-\mathrm{Pe}_a^{-1}$', fontsize=6.3); lab(ax, '(d)', -0.3)

ax = fig.add_subplot(gs[1, 1])
lcs = np.array([r['l_c'] for r in rows if r['kind'] == 'lc']); nl = np.array([r['foci'] for r in rows if r['kind'] == 'lc'])
o = np.argsort(lcs); lcs, nl = lcs[o], nl[o]; m = nl > 0
ax.plot(lcs[m], L / nl[m], 'o', color=C[0], ms=4, label='simulation')
ax.plot(lcs[~m], [2] * (~m).sum(), 'x', color='k', ms=5); ax.text(1.5, 4, 'stable', fontsize=6.3, ha='center')
lg = np.linspace(1.6, 13, 80); lst, lmx = [], []
for l in lg:
    s = linear.growth(k, 2.0, 0.7, l).real; u = k[s > 0]
    lst.append(2 * np.pi / k[s.argmax()] if len(u) else np.nan); lmx.append(2 * np.pi / u.min() if len(u) else np.nan)
ax.plot(lg, lst, color=C[1], ls=':', label=r'$\lambda^*$ (fastest)')
ax.plot(lg, lmx, color=C[1], label=r'$\lambda_{\max}=2\pi/k_-$')
ax.plot(lg, [linear.lambda_max_asymptote(2.0, 0.7, l) for l in lg], color='0.5', ls='--', lw=0.8,
        label=r'$2\pi\ell_c/\sqrt{0.4}$')
ax.set_yscale('log'); ax.set_xscale('log'); ax.set_ylim(1.5, 1500)
ax.set_xlabel(r'$\ell_c/\ell_h$'); ax.set_ylabel(r'spacing $\lambda/\ell_h$'); ax.legend(fontsize=5.6, loc='upper left'); lab(ax, '(e)', -0.3)

ax = fig.add_subplot(gs[1, 2])
dh = np.load(f'{DATA}/cortex_hopf.npz'); tmin = 0.7 * dh['t'][-1]
im, _ = kymo(ax, 'cortex_hopf.npz', 'slow fuel: traveling waves', tmin=tmin); lab(ax, '(f)', -0.3)
cb = fig.colorbar(im, ax=ax, pad=0.03, fraction=0.05); cb.ax.tick_params(labelsize=6)
fig.savefig(f'{FIGS}/fig3.pdf', bbox_inches='tight'); print('saved figs/fig3.pdf')
m = dh['t'] >= tmin
print('wave angular frequency:', round(analysis.dominant_angular_frequency(dh['t'][m], dh['rho'][m][:, 40]), 3))
