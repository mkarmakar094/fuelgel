"""Fig. 5 (revision): coupled density-fuel-director stability.
(a) Re s_max(k, phi) for a stiff nematic; (b),(c) stability diagrams from the full
3x3 problem (max over k and phi) for a stiff and a soft nematic, with the exact
density-fuel threshold Pe_c [Eq. (16)] and the fuel-blind splay threshold."""
import numpy as np, matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import _path
from _path import FIGS
from fuelgel import linear
from fuelgel.plotting import set_style, C, lab
set_style()
LC = np.sqrt(10.0); A, LAM, ER = 0.5, 0.5, 1.0
kg = np.concatenate([np.logspace(-3, -1, 20), np.linspace(0.11, 3, 90)])
ph = np.linspace(0, np.pi / 2, 25)
K, PH = np.meshgrid(kg, ph)

def classify(Pe, ce, Dt):
    try:
        S = np.linalg.eigvals(linear.coupled_matrices(K, PH, Pe, ce, LC, alpha=A, lam=LAM,
                                                      Dtheta=Dt, eta_r=ER)).real.max(-1)
    except ValueError:
        return np.nan
    if S.max() <= 1e-10: return 0
    i, j = np.unravel_index(S.argmax(), S.shape)
    if ph[i] > np.pi / 4: return 3                       # splay-dominated
    s0 = S[0]; return 2 if s0[:3].max() > 1e-10 else 1   # density: long-wave / finite-k

fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.3), gridspec_kw=dict(wspace=0.62))
ax = axs[0]; kk = np.linspace(1e-3, 1.3, 200); pp = np.linspace(0, np.pi / 2, 91)
KK, PP = np.meshgrid(kk, pp)
S = np.linalg.eigvals(linear.coupled_matrices(KK, PP, 2.0, 0.7, LC, alpha=A, lam=LAM, Dtheta=1.0, eta_r=ER)).real.max(-1)
im = ax.pcolormesh(kk, pp / np.pi, S, cmap='RdBu_r', vmin=-0.15, vmax=0.15, shading='auto', rasterized=True)
ax.contour(kk, pp / np.pi, S, levels=[0], colors='k', linewidths=0.8)
cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.06); cb.ax.set_title(r'$\mathrm{Re}\,s$', fontsize=6.5); cb.ax.tick_params(labelsize=6)
ax.set_xlabel(r'$k\ell_h$'); ax.set_ylabel(r'angle $\phi/\pi$ of $\mathbf{k}$ to $\mathbf{n}$')
ax.set_title(r'$\mathrm{Pe}_a=2$, $\chi\varepsilon_0=0.7$, $D_\theta=1$', fontsize=7); lab(ax, '(a)', -0.32)
cm = ListedColormap(['#f2f3f4', '#fde2c8', '#c9daf0', '#d5f5e3'])
Pes = np.linspace(1.0, 5.0, 48); ces = np.linspace(0, 1.2, 48)
for ax, Dt, tag in [(axs[1], 1.0, '(b)'), (axs[2], 0.3, '(c)')]:
    M = np.array([[classify(P, c, Dt) for P in Pes] for c in ces])
    ax.pcolormesh(Pes, ces, M, cmap=cm, vmin=0, vmax=3, shading='auto', rasterized=True)
    cl = np.linspace(0, 1.2, 200)
    ax.plot([linear.neutral_curve(c, LC) for c in cl], cl, color=C[1], lw=1.3, label=r'$\mathrm{Pe}_a^c$, Eq. (16)')
    ax.plot(Pes, 1 - 1 / Pes, 'k--', lw=0.8, label=r'$1-\mathrm{Pe}_a^{-1}$')
    Ps = linear.splay_threshold(A, LAM, Dt); ax.axvline(Ps, color=C[3], lw=1.3, label=r'splay, $D_\theta/[(1-\lambda)\alpha]$')
    ax.set_xlim(1, 5); ax.set_ylim(0, 1.2); ax.set_xlabel(r'$\mathrm{Pe}_a$'); ax.set_ylabel(r'$\chi\varepsilon_0$')
    ax.set_title(fr'full coupled problem, $D_\theta={Dt}$', fontsize=7); lab(ax, tag, -0.28)
axs[1].text(1.1, 1.05, 'stable', fontsize=6.5); axs[1].text(2.3, 0.8, 'finite-$k$', fontsize=6.5)
axs[1].text(2.0, 0.12, 'long-wave', fontsize=6.5); axs[1].text(4.15, 0.6, 'splay', fontsize=6.5, rotation=90)
axs[2].text(2.8, 0.6, 'splay (fuel-blind)', fontsize=6.5, ha='center')
axs[1].legend(fontsize=5.2, loc='upper right', frameon=True, framealpha=0.9, edgecolor='none')
fig.savefig(f'{FIGS}/fig5_coupled.pdf', bbox_inches='tight'); print('saved figs/fig5_coupled.pdf')
