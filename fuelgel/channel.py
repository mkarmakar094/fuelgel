"""Spontaneous flow in a channel with fuel feedback, Eqs. (19), and the
weakly nonlinear amplitude equation, Eq. (20) / App. F.

Dimensionless (units h and gamma h^2/K), contractile splay mode with lambda = 0,
v_x sign flipped for convenience:
    d_t theta = theta'' + a [ g(c) s - <g s> ],          s = sin(2 theta)/2
    d_y v_x   = 2 a [ g(c) s - <g s> ]
    d_t c     = D c'' + ks (cs - c) - R m(c) - Omega g(c) s d_y v_x
theta Dirichlet (theta=0 at walls), c Neumann (no flux).
Supply split: d0 = ks + R mu, with ks = ks_frac * d0.
"""
import numpy as np
from scipy.linalg import solve_banded

A_CRIT = 4 * np.pi**2

def simulate(a, chi=0.8, Omega=0.5, D=10.0, d0=10.0, mu=0.5, ks_frac=0.5,
             N=129, T=15.0, dt=1e-3, A0=1e-2, nsave=200):
    """Integrate Eqs. (19) from theta = A0 sin(2 pi y), c = 1.
    Returns dict: y, t, A(t), theta, c, u (velocity profile), P (dissipation <(d_y v)^2>),
    rw_mean (<r_w>)."""
    y = np.linspace(0, 1, N); h = y[1] - y[0]
    ks = ks_frac * d0; R = (d0 - ks) / mu; cs = 1 + R / ks
    kap = chi / (1 - chi) if chi > 0 else None
    kapm = mu / (1 - mu)
    g = (lambda c: (1 + kap) * c / (c + kap)) if kap else (lambda c: np.ones_like(c))
    m = lambda c: (1 + kapm) * c / (c + kapm)
    w = np.ones(N) * h; w[0] = w[-1] = h / 2           # trapezoid weights
    avg = lambda q: (w * q).sum()
    th = A0 * np.sin(2 * np.pi * y); c = np.ones(N)
    n = N - 2; r = dt / h**2
    Ath = np.zeros((3, n)); Ath[0, 1:] = -r; Ath[1, :] = 1 + 2 * r; Ath[2, :-1] = -r
    Ac = np.zeros((3, N)); Ac[0, 1:] = -D * r; Ac[1, :] = 1 + 2 * D * r + dt * ks; Ac[2, :-1] = -D * r
    Ac[0, 1] = -2 * D * r; Ac[2, -2] = -2 * D * r     # Neumann (ghost points)
    ts, As = [], []
    nst = int(round(T / dt)); ev = max(1, nst // nsave)
    for it in range(nst):
        gc = g(np.clip(c, 1e-6, None)); S = gc * np.sin(2 * th) / 2
        dudy = 2 * a * (S - avg(S))
        th[1:-1] = solve_banded((1, 1), Ath, th[1:-1] + dt * a * (S - avg(S))[1:-1])
        src = ks * cs - R * m(np.clip(c, 1e-6, None)) - Omega * S * dudy
        c = solve_banded((1, 1), Ac, c + dt * src)
        if it % ev == 0:
            ts.append(it * dt); As.append(2 * avg(th * np.sin(2 * np.pi * y)))
    gc = g(np.clip(c, 1e-6, None)); S = gc * np.sin(2 * th) / 2; dudy = 2 * a * (S - avg(S))
    u = np.concatenate([[0], np.cumsum((dudy[1:] + dudy[:-1]) / 2 * h)])
    return dict(y=y, t=np.array(ts), A=np.array(As), theta=th, c=c, u=u,
                P=avg(dudy**2), rw_mean=avg(Omega * S * dudy))

def Lambda(d0, D):
    """Lambda = 1/d0 + 1/[2(d0 + 16 pi^2 D)], Eq. (20)."""
    return 1 / d0 + 1 / (2 * (d0 + 16 * np.pi**2 * D))

def Phi(a, chi, Omega, D, d0):
    """Phi = 2 a chi Omega Lambda, Eq. (21)."""
    return 2 * a * chi * Omega * Lambda(d0, D)

def amplitude_theory(a, chi, Omega, D, d0, ac=A_CRIT):
    """Saturated amplitude A_sat^2 = (a-ac)/[a/2 + a^2 chi Omega Lambda] (App. F)."""
    A2 = (a - ac) / (a / 2 + a**2 * chi * Omega * Lambda(d0, D))
    return np.maximum(A2, 0.0)
