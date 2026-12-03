"""Fig. 1: schematic of the fuel-limited cortex and its feedback loops."""
import numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle
import _path
from _path import FIGS
from fuelgel.plotting import set_style, C, lab
set_style()
fig=plt.figure(figsize=(7.0,2.55))
ax=fig.add_axes([0.0,0.0,0.47,1]); ax.set_xlim(0,10); ax.set_ylim(0,6); ax.axis('off')
lab(ax,'(a)',0.02,0.93)
# membrane + cortex band
ax.fill_between([0.4,9.6],3.0,4.3,color='#f5e6d3',zorder=0)
ax.plot([0.4,9.6],[4.3,4.3],color='k',lw=1.6); ax.text(9.65,4.35,'membrane',fontsize=6.5,va='bottom',ha='right')
rng=np.random.default_rng(3)
# density profile modulation: filaments denser at x~3 and 7
for i in range(70):
    x=rng.uniform(0.6,9.4)
    if rng.uniform()>0.45+0.45*np.cos(2*np.pi*(x-3)/4)**2: continue
    y=rng.uniform(3.15,4.15); th=rng.normal(0,0.12)
    ax.plot([x-0.32*np.cos(th),x+0.32*np.cos(th)],[y-0.32*np.sin(th),y+0.32*np.sin(th)],color=C[0],lw=0.9)
for x0 in [3.0,7.0]:
    for j in range(6):
        ax.add_patch(Circle((x0+rng.normal(0,0.35),rng.uniform(3.25,4.05)),0.07,color=C[1],zorder=3))
    for s in [-1,1]:
        ax.add_patch(FancyArrowPatch((x0+s*1.7,3.65),(x0+s*0.6,3.65),arrowstyle='-|>',mutation_scale=8,color='k',lw=0.9))
ax.text(5.0,4.62,r'director $\mathbf{n}\parallel\hat{\mathbf{x}}$, contractile flow $\mathbf{v}$',ha='center',fontsize=7)
# cytosol ATP field
xs=np.linspace(0.4,9.6,200); cc=1-0.35*np.exp(-((xs-3)/0.8)**2)-0.35*np.exp(-((xs-7)/0.8)**2)
ax.fill_between(xs,1.1,1.1+1.6*cc,color='#d5f5e3',zorder=0); ax.plot(xs,1.1+1.6*cc,color=C[3],lw=1)
ax.text(0.5,1.25,r'cytosolic fuel $c(x,t)$ (ATP)',fontsize=7,color=C[3])
for x0 in [3.0,7.0]:
    ax.add_patch(FancyArrowPatch((x0,2.35),(x0,3.05),arrowstyle='-|>',mutation_scale=8,color=C[3],lw=1))
ax.text(3.2,2.6,r'$r_0+r_w$',fontsize=6.5,color=C[3])
for x0 in [1.2,5.0,8.8]:
    ax.add_patch(FancyArrowPatch((x0,0.35),(x0,1.0),arrowstyle='-|>',mutation_scale=8,color='0.4',lw=0.9))
ax.text(5.0,0.05,r'finite supply $k_s(c_s-c)$, diffusion $D_c$',fontsize=7,ha='center',color='0.3')
# (b) feedback loop
bx=fig.add_axes([0.5,0.0,0.5,1]); bx.set_xlim(-1.2,10); bx.set_ylim(0,6); bx.axis('off'); lab(bx,'(b)',0.0,0.93)
nodes={'rho':(2.0,4.6,r'motors $\rho$'),'sig':(7.8,4.6,r'active stress $\sigma^{\rm a}$'),
       'v':(7.8,1.4,r'flow $\mathbf{v}$'),'c':(2.0,1.4,r'fuel $c$')}
for k_,(x,y,t) in nodes.items():
    bx.add_patch(FancyBboxPatch((x-1.3,y-0.42),2.6,0.84,boxstyle='round,pad=0.08',fc='white',ec='k',lw=0.8))
    bx.text(x,y,t,ha='center',va='center',fontsize=7.5)
def arr(p,q,col,sty='-|>',rad=0.0,lw=1.2):
    bx.add_patch(FancyArrowPatch(p,q,arrowstyle=sty,mutation_scale=10,color=col,lw=lw,connectionstyle=f'arc3,rad={rad}'))
arr((3.4,4.6),(6.4,4.6),C[0]); bx.text(4.9,4.85,r'$+$  activity ($\mathrm{Pe}_a$)',fontsize=6.6,color=C[0],ha='center')
arr((7.8,4.1),(7.8,1.9),C[0]); bx.text(8.05,3.0,r'$+$',fontsize=7,color=C[0])
arr((6.5,1.75),(3.0,4.1),C[0]); bx.text(6.55,2.35,r'$+$ advection',fontsize=6.6,color=C[0],rotation=-33)
arr((2.9,1.85),(6.6,4.15),C[3]); bx.text(3.55,2.55,r'$+\,\chi$',fontsize=7,color=C[3])
arr((1.5,4.1),(1.5,1.9),C[1],sty='-[',lw=1.4); bx.text(-1.15,3.0,'$-$ basal\nhydrolysis\n($\\varepsilon_0$)',fontsize=6.4,color=C[1],va='center')
arr((6.5,1.15),(3.3,1.15),C[1],sty='-[',lw=1.4)
bx.text(4.9,0.55,r'$-$ work-dependent hydrolysis',fontsize=6.6,color=C[1],ha='center')
bx.text(4.9,0.1,r'$r_w=-\sigma^{\rm a}\!:\!E/(e\,\Delta\mu)$ (second law: $e\leq1$)',fontsize=6.4,color=C[1],ha='center')
fig.savefig(f'{FIGS}/fig1.pdf',bbox_inches='tight'); print('saved figs/fig1.pdf')
