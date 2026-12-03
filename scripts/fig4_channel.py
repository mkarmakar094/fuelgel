"""Fig. 4: spontaneous flow with fuel feedback (needs make_data.py channel)."""
import numpy as np, matplotlib.pyplot as plt
import _path
from _path import FIGS, DATA
from fuelgel import channel
from fuelgel.plotting import set_style, C, lab
set_style()
d = np.load(f'{DATA}/channel.npz'); ac = channel.A_CRIT; chi, Om, D = 0.8, 0.5, 10.0
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.25), gridspec_kw=dict(wspace=0.5))
ax = axs[0]; y = d['y']
ax.plot(d['thb'], y, color='0.6', lw=0.9, ls='--', label=r'$\theta$ bath'); ax.plot(d['th'], y, color=C[0], label=r'$\theta$')
s = 0.6 / np.abs(d['ub']).max()
ax.plot(d['ub'] * s, y, color='0.6', lw=0.9, ls=':'); ax.plot(d['u'] * s, y, color=C[1], label=r'$v_x$ (scaled)')
ax.plot((d['c'] - 1) * 10, y, color=C[3], label=r'$10\,(c-c_0)$')
ax.axvline(0, color='k', lw=0.4); ax.set_ylabel(r'$y/h$'); ax.set_xlabel('fields')
ax.legend(fontsize=5.6, loc='upper center', bbox_to_anchor=(0.5, -0.3), ncol=2, handlelength=1.5); ax.set_xlim(-2, 0.9); lab(ax, '(a)', -0.3)
ax = axs[1]; e = d['epsl']; ef = np.linspace(0, 0.32, 100)
for i, (key, lbl) in enumerate([('bath', 'fixed bath'), ('100.0', r'$d_0=100$'), ('10.0', r'$d_0=10$'), ('1.0', r'$d_0=1$')]):
    ax.plot(e, d['A_' + key]**2, ['o', 's', '^', 'D'][i], color=C[i], ms=3.5, label=lbl)
    ax.plot(ef, channel.amplitude_theory(ac * (1 + ef), chi, 0. if key == 'bath' else Om, D, 1. if key == 'bath' else float(key)), color=C[i], lw=1)
ax.set_xlabel(r'$(a-a_c)/a_c$'); ax.set_ylabel(r'$A_{\rm sat}^2$'); ax.legend(fontsize=5.6); ax.set_xlim(0, 0.32); ax.set_ylim(0, 0.6); lab(ax, '(b)', -0.3)
ax = axs[2]; d0 = d['d0s']; a = 1.1 * ac; Ab2 = (a - ac) / (a / 2)
ax.semilogx(d0, d['Asup']**2 / Ab2, 'o', color=C[0], ms=3.5, label=r'$A_{\rm sat}^2/A_{\rm bath}^2$')
ax.semilogx(d0, d['P'] / d['Pbath'], 's', color=C[1], ms=3, mfc='white', label=r'$\mathcal{P}/\mathcal{P}_{\rm bath}$')
dd = np.logspace(-0.5, 3, 200)
ax.semilogx(dd, 1 / (1 + channel.Phi(a, chi, Om, D, dd)), color='k', lw=1, label=r'$1/(1+\Phi)$')
ax.set_xlabel(r'fuel supply $d_0=k_s+R\mu$'); ax.set_ylabel('flow relative to bath'); ax.set_ylim(0, 1.05)
ax2 = ax.twinx(); ax2.semilogx(d0, d['cmin'], '^-', color=C[3], ms=3, lw=0.7)
ax2.set_ylabel(r'$\min c/c_0$', color=C[3]); ax2.tick_params(axis='y', colors=C[3], labelsize=6.5)
ax.legend(fontsize=5.6, loc='upper left'); lab(ax, '(c)', -0.3)
fig.savefig(f'{FIGS}/fig4.pdf', bbox_inches='tight'); print('saved figs/fig4.pdf')
