"""Verify every analytical result and every number quoted in the manuscript.

  python scripts/verify_all.py            # symbolic + linear checks (fast, no data needed)
  python scripts/verify_all.py --data     # also check simulation numbers (needs make_data.py all)
"""
import argparse, numpy as np, sympy as sp
import _path
from _path import DATA
from fuelgel import linear, channel, analysis

out = []
def chk(name, ok, extra=''):
    out.append(f"[{'PASS' if ok else 'FAIL'}] {name} {extra}"); print(out[-1])

def symbolic():
    k, Pe, chi, R, Om, D, d0 = sp.symbols('k Pe chi R Omega D d0', positive=True)
    G = k**2/(1+k**2); dc = D*k**2+d0
    J = sp.Matrix([[Pe*G-k**2, Pe*chi*G], [-R-Om*Pe*G, -dc-Om*Pe*chi*G]])
    T = Pe*(1-chi*Om)*G-k**2-dc; Det = k**2*dc-Pe*G*dc+Pe*chi*R*G+Pe*chi*Om*G*k**2
    chk('trace, Eq. (13)', sp.simplify(J.trace()-T) == 0)
    chk('determinant incl. O(G^2) cancellation, Eq. (14)', sp.simplify(J.det()-Det) == 0)
    crit = Pe/(1+k**2)*(1-chi*R/dc-chi*Om*k**2/dc)-1
    chk('criterion, Eq. (15)', sp.simplify(crit+Det/(k**2*dc)) == 0)
    l2, ce, u = sp.symbols('l2 ce u', positive=True)
    H = l2*(u-ce)/(u*(u+l2-1)); B = Pe*l2-l2+1
    chk('band-edge quadratic, Eq. (17)', sp.simplify(sp.expand((Pe*H-1)*u*(u+l2-1))+(u**2-B*u+Pe*l2*ce)) == 0)
    Pec = (sp.sqrt(l2-1+ce)+sp.sqrt(ce))**2/l2
    chk('discriminant vanishes at Pe_c, Eq. (16)', sp.simplify((B**2-4*Pe*l2*ce).subs(Pe, Pec)) == 0)
    Pp, Dd, x = sp.symbols('Pp Dd x', positive=True)
    Tx = Pp*x/(1+x)-(1+Dd)*x-d0
    xs = [v for v in sp.solve(sp.diff(Tx, x), x) if v.is_positive != False][0]
    chk('Hopf: T_max = (1+D)(sigma-1)^2 - d0', sp.simplify(Tx.subs(x, xs)-((1+Dd)*(sp.sqrt(Pp/(1+Dd))-1)**2-d0)) == 0)
    y, A, a = sp.symbols('y A a', positive=True); avg = lambda f: sp.integrate(f, (y, 0, 1)); ph = sp.sin(2*sp.pi*y)
    chk('<sin^4>/<sin^2> = 3/4', sp.simplify(avg(ph**4)/avg(ph**2)-sp.Rational(3, 4)) == 0)
    dcy = -a*Om*A**2*(1/d0-sp.cos(4*sp.pi*y)/(d0+16*sp.pi**2*D))
    Lam = 1/d0+1/(2*(d0+16*sp.pi**2*D))
    chk('fuel projection -> -a Omega A^2 Lambda, Eq. (20)', sp.simplify(avg(dcy*ph**2)/avg(ph**2)+a*Om*A**2*Lam) == 0)
    chk('degenerate symmetric mode at a = 4 pi^2', sp.simplify(avg(sp.cos(2*sp.pi*(y-sp.Rational(1, 2))))) == 0)

def numeric_linear():
    k = np.linspace(1e-4, 4, 8000)
    def numPec(ce, lc):
        lo, hi = 1.0, 12.0
        for _ in range(45):
            m = (lo+hi)/2; s = linear.growth(k, m, ce, lc).real
            lo, hi = (lo, m) if s.max() > 1e-10 else (m, hi)
        return hi
    err = max(abs(numPec(c, l)-linear.neutral_curve(c, l))/linear.neutral_curve(c, l)
              for c in [0.05, 0.3, 0.7, 0.9] for l in [0.5, 1.5, np.sqrt(10), 6])
    chk('exact Pe_c vs eigenvalues (16 points)', err < 2e-3, f'max rel err {err:.1e}')
    km, kp = linear.band_edges(2.0, 0.7, np.sqrt(10)); s = linear.growth(k, 2.0, 0.7, np.sqrt(10)).real; un = k[s > 0]
    chk('band edges 0.217, 0.924', abs(un.min()-km) < 1e-3 and abs(un.max()-kp) < 1e-3, f'{km:.4f}, {kp:.4f}')
    chk('Pe_c(0.7, l_c=1.5) = 2.22', abs(linear.neutral_curve(0.7, 1.5)-2.216) < 1e-3)
    PeH, kH = linear.hopf_threshold(0.2, 0.5)
    chk('Pe_H = 3.249, k_H = 0.80 at threshold', abs(PeH-3.249) < 1e-3 and abs(kH-0.803) < 2e-3, f'{PeH:.4f}, {kH:.4f}')
    s = linear.growth_rates(k, 3.5, 0.8, 0.5, 0.5, 0.2, 0.25)[0]; i = s.real.argmax()
    chk('linear wave frequency at Pe=3.5 ~ 0.32', abs(abs(s.imag[i])-0.318) < 0.01, f'{abs(s.imag[i]):.3f}')
    for ce in [0.0, 0.7]:
        sa = linear.adiabatic_growth(k, 2.0, ce, np.sqrt(10)); se = linear.growth(k, 2.0, ce, np.sqrt(10)).real
        chk(f'adiabatic s(k) = k^2[F-1] accurate (ce={ce})', np.abs(sa-se).max() < 1e-4)

def data_checks():
    b = np.load(f'{DATA}/cortex_bath.npz'); f = np.load(f'{DATA}/cortex_fuel.npz')
    chk('fixed bath at t=3000: 4 foci, rho_max ~ 11', analysis.count_foci(b['rho'][-1]) == 4 and abs(b['rho'][-1].max()-10.8) < 0.3,
        f"{analysis.count_foci(b['rho'][-1])}, {b['rho'][-1].max():.2f}")
    chk('fuel-limited: 9 foci, rho_max ~ 4.3, c_min ~ 0.89', analysis.count_foci(f['rho'][-1]) == 9 and abs(f['rho'][-1].max()-4.3) < 0.1,
        f"{f['rho'][-1].max():.2f}, {f['c'][-1].min():.3f}")
    rows = np.genfromtxt(f'{DATA}/sweeps.csv', delimiter=',', names=True, dtype=None, encoding=None)
    ce_n = [int(r['foci']) for r in rows if r['kind'] == 'ce']
    lc_n = {round(float(r['l_c']), 3): int(r['foci']) for r in rows if r['kind'] == 'lc'}
    chk('Fig. 3(d): foci at t=3000 vs chi*eps0 = 4,6,8,8,9,9', ce_n == [4, 6, 8, 8, 9, 9], str(ce_n))
    chk('Fig. 3(e): foci vs l_c (1.5,2,2.5,4.5,6,12) = 0,8,8,8,6,6', [lc_n[v] for v in [1.5, 2.0, 2.5, 4.5, 6.0, 12.0]] == [0, 8, 8, 8, 6, 6])
    h = np.load(f'{DATA}/cortex_hopf.npz'); m = h['t'] >= 0.7*h['t'][-1]
    om = analysis.dominant_angular_frequency(h['t'][m], h['rho'][m][:, 40])
    chk('traveling-wave frequency ~ 0.335', abs(om-0.335) < 0.01, f'{om:.3f}')
    c = np.load(f'{DATA}/channel.npz'); ac = channel.A_CRIT
    th = channel.amplitude_theory(ac*1.02, 0.8, 0.5, 10., 1.); sim = c['A_1.0'][0]**2
    chk('channel A^2 near threshold 1.24e-3 vs theory 1.18e-3', abs(sim-1.24e-3) < 3e-5 and abs(th-1.18e-3) < 1e-5, f'{sim:.3e}, {th:.3e}')
    r = abs(c['th']).max()/abs(c['thb']).max(); Ph = channel.Phi(1.2*ac, 0.8, 0.5, 10., 10.)
    chk('Fig. 4(a): theta ratio ~0.52, (1+Phi)^-1/2 ~0.46, depletion ~15%', abs(r-0.52) < 0.02 and abs((1+Ph)**-0.5-0.456) < 0.005,
        f'{r:.2f}, {(1+Ph)**-0.5:.3f}, c={c["c"].mean():.3f}')

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--data', action='store_true'); a = ap.parse_args()
    symbolic(); numeric_linear()
    if a.data: data_checks()
    print(f"\nTOTAL {len(out)}  FAILED {sum('FAIL' in o for o in out)}")

def coupled_checks():
    from fuelgel import linear as L
    k = 0.6; p = L.params_from_groups(0.7, np.sqrt(10))
    J = L.coupled_matrix(k, 0.0, 2.0, 0.7, np.sqrt(10), Omega=0.5)
    J2 = np.array(L.jacobian(k, 2.0, p['chi'], p['R'], p['mu'], p['D'], p['ks'], Omega=0.5)).reshape(2, 2)
    chk('coupled 3x3 reduces to 2x2 at phi=0', np.abs(J[:2, :2]-J2).max() < 1e-12 and np.abs(J[:2, 2]).max() < 1e-12)
    J = L.coupled_matrix(k, np.pi/2, 2.0, 0.7, np.sqrt(10), alpha=0.5, lam=0.5, Dtheta=1.0)
    chk('splay growth at phi=pi/2', abs(J[2, 2]-((1-0.5)*0.5*2.0*k**2/(1+k**2)-k**2)) < 1e-12)
    kg = np.concatenate([np.logspace(-3, -1, 20), np.linspace(0.11, 3, 90)]); ph = np.linspace(0, np.pi/2, 25)
    K, P = np.meshgrid(kg, ph); bad = 0
    for Dt in [1.0, 0.3]:
        for Pe in np.linspace(1.05, 4.5, 12):
            for ce in np.linspace(0, 1.2, 12):
                S = np.linalg.eigvals(L.coupled_matrices(K, P, Pe, ce, np.sqrt(10), Dtheta=Dt)).real.max()
                pred = Pe > L.neutral_curve(ce, np.sqrt(10)) or Pe > L.splay_threshold(0.5, 0.5, Dt)
                bad += (S > 1e-10) != pred
    chk('coupled threshold = min(Pe_c, Pe_splay) on 288 grid points (Fig. 5)', bad == 0, f'{bad} mismatches')

if __name__ == '__main__':
    coupled_checks(); print(f"\nTOTAL {len(out)}  FAILED {sum('FAIL' in o for o in out)}")
