"""Reduced 1D model of a fuel-limited contractile gel, Eqs. (11) of the manuscript:

    (1 - d_x^2) v = Pe d_x[ f(rho) g(c) ]
    d_t rho = -d_x(rho v) + d_x^2 rho
    d_t c   = D d_x^2 c + ks (cs - c) - R f(rho) m(c) + Omega f(rho) g(c) d_x v

f(rho) = 1 + rs tanh((rho-1)/rs)           saturating tension, f(1)=f'(1)=1
g(c)   = (1+kg) c/(c+kg),  kg = chi/(1-chi)   g(1)=1, g'(1)=chi   (Michaelis-Menten)
m(c)   = (1+km) c/(c+km),  km = mu/(1-mu)     m(1)=1, m'(1)=mu

Numerics (App. G): pseudo-spectral, periodic, first-order IMEX
(diffusion and linear fuel relaxation implicit, everything else explicit).
"""
from dataclasses import dataclass, asdict
import numpy as np
from .linear import params_from_groups

@dataclass
class CortexParams:
    Pe: float = 2.0          # active Peclet number
    chi: float = 0.8         # g'(1); set 0 for the fixed bath (g = 1)
    R: float = 87.5          # basal consumption rate
    mu: float = 0.5          # m'(1)
    D: float = 1000.0        # D_c/D_rho
    ks: float = 56.25        # supply rate
    Omega: float = 0.0       # work number (0 in the paper's 1D simulations)
    rs: float = 2.0          # saturation scale of f(rho)
    fform: str = "tanh"      # 'tanh': 1+rs*tanh((rho-1)/rs); 'algebraic': 1+(rho-1)/sqrt(1+((rho-1)/rs)^2)

    @property
    def cs(self):
        return 1.0 + self.R / self.ks

    @classmethod
    def from_groups(cls, Pe, ce, lc, chi=0.8, mu=0.5, D=1000.0, Omega=0.0, rs=2.0,
                    fixed_bath=False, fform="tanh"):
        """Build parameters from (Pe, chi*eps0, l_c). With fixed_bath=True the stress
        does not feel the fuel (chi -> 0), i.e. the classical model of Bois et al."""
        p = params_from_groups(ce, lc, chi, mu, D)
        return cls(Pe=Pe, chi=0.0 if fixed_bath else chi, R=p["R"], mu=mu, D=D,
                   ks=p["ks"], Omega=Omega, rs=rs, fform=fform)

def _f(rho, rs, fform="tanh"):
    if fform == "algebraic":
        u = rho - 1.0
        return 1.0 + u / np.sqrt(1.0 + (u / rs)**2)
    return 1.0 + rs * np.tanh((rho - 1.0) / rs)

def _mm(c, s):
    """Normalized Michaelis-Menten with log-sensitivity s at c=1 (s=0 -> constant 1)."""
    if s <= 0:
        return np.ones_like(c)
    kk = s / (1.0 - s)
    return (1.0 + kk) * c / (c + kk)

def simulate(p: CortexParams, L=100.0, N=256, T=2000.0, dt=5e-3, nsave=400,
             seed=1, amp=1e-2, rho0=None, c0=None, progress=False):
    """Integrate Eqs. (11). Returns dict with x, t, rho[t,x], c[t,x], v[t,x], params.

    Notes
    -----
    * dt must satisfy dt*Pe*max|f g| << 1 (explicit active term); 4e-3 - 5e-3 is safe
      for Pe <= 4.
    * With chi = 0 the stress is fuel-independent (fixed bath); the fuel field is
      still integrated but does not feed back.
    """
    x = np.linspace(0, L, N, endpoint=False)
    k = 2 * np.pi * np.fft.rfftfreq(N, L / N)
    rng = np.random.default_rng(seed)
    rho = (1 + amp * rng.standard_normal(N)) if rho0 is None else np.array(rho0, float)
    rho += 1 - rho.mean() if rho0 is None else 0.0
    c = np.ones(N) if c0 is None else np.array(c0, float)
    cs = p.cs
    Lr = 1.0 / (1 + dt * k**2)
    Lc = 1.0 / (1 + dt * (p.D * k**2 + p.ks))
    nsteps = int(round(T / dt)); every = max(1, nsteps // nsave)
    R_out, C_out, V_out, t_out = [], [], [], []
    for n in range(nsteps):
        cc = np.clip(c, 1e-6, None)
        fr = _f(rho, p.rs, p.fform)
        Tn = fr * _mm(cc, p.chi)
        vh = p.Pe * 1j * k * np.fft.rfft(Tn) / (1 + k**2)
        v = np.fft.irfft(vh, N)
        if n % every == 0:
            R_out.append(rho.copy()); C_out.append(c.copy()); V_out.append(v.copy()); t_out.append(n * dt)
            if progress and (n // every) % 50 == 0:
                print(f"  t = {n*dt:8.1f} / {T}", flush=True)
        dxv = np.fft.irfft(1j * k * vh, N)
        Nr = -1j * k * np.fft.rfft(rho * v)
        Nc = np.fft.rfft(p.ks * cs - p.R * fr * _mm(cc, p.mu) + p.Omega * Tn * dxv)
        rho = np.fft.irfft((np.fft.rfft(rho) + dt * Nr) * Lr, N)
        c = np.fft.irfft((np.fft.rfft(c) + dt * Nc) * Lc, N)
    # always store the final state at t = T
    cc = np.clip(c, 1e-6, None)
    v = np.fft.irfft(p.Pe * 1j * k * np.fft.rfft(_f(rho, p.rs, p.fform) * _mm(cc, p.chi)) / (1 + k**2), N)
    R_out.append(rho.copy()); C_out.append(c.copy()); V_out.append(v.copy()); t_out.append(nsteps * dt)
    return dict(x=x, t=np.array(t_out), rho=np.array(R_out), c=np.array(C_out),
                v=np.array(V_out), params=asdict(p), L=L, N=N, dt=dt)

def save(result, path):
    """Save a simulate() result to .npz (params stored as a string)."""
    np.savez_compressed(path, x=result["x"], t=result["t"], rho=result["rho"], c=result["c"],
                        v=result["v"], params=str(result["params"]))

def load(path):
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}
