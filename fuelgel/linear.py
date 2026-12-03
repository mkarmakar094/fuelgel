"""Linear stability of the reduced (phi = 0) density-fuel problem.

Dimensionless units: lengths in l_h = sqrt(eta/Gamma), times in l_h^2/D_rho,
rho in rho_0, c in c_0  (manuscript Sec. III).

Parameters (manuscript symbol -> argument)
    Pe_a       -> Pe      active Peclet number
    chi        -> chi     log-sensitivity of active stress to fuel, g'(1)
    R          -> R       basal consumption rate (dimensionless)
    mu         -> mu      log-sensitivity of consumption to fuel, m'(1)
    D          -> D       D_c / D_rho
    k_s        -> ks      supply (regeneration) rate
    Omega      -> Omega   work number Omega = zeta rho_0/(e c_0)
    kappa      -> kappa   motor turnover k_off l_h^2/D_rho  (0 in the paper)
Derived groups
    d0 = ks + R mu,  l_c = sqrt(D/d0),  eps0 = R/d0,  ce = chi*eps0 (metabolic coupling)
"""
import numpy as np

# ----------------------------------------------------------------- parameters
def params_from_groups(ce, lc, chi=0.8, mu=0.5, D=1000.0):
    """Microscopic parameters (R, ks, cs, d0) from the controlling groups
    chi*eps0 = ce and screening length l_c (manuscript App. G).

    Returns dict with keys chi, R, mu, D, ks, d0, cs, eps0.
    Requires ks > 0, i.e. ce < chi/mu."""
    d0 = D / lc**2
    if chi <= 0:
        R = 0.0
    else:
        R = d0 * ce / chi
    ks = d0 - R * mu
    if ks <= 0:
        raise ValueError(f"ks = {ks:.3g} <= 0: need ce < chi/mu = {chi/mu:.3g}")
    cs = 1.0 + R / ks
    return dict(chi=chi, R=R, mu=mu, D=D, ks=ks, d0=d0, cs=cs, eps0=R / d0)

# ----------------------------------------------------------------- dispersion
def jacobian(k, Pe, chi, R, mu, D, ks, Omega=0.0, kappa=0.0):
    """Entries (J11, J12, J21, J22) of the 2x2 Jacobian (App. C), f'(1)=1."""
    k = np.asarray(k, dtype=float)
    G = k**2 / (1 + k**2)
    dr = k**2 + kappa
    dc = D * k**2 + ks + R * mu
    J11 = Pe * G - dr
    J12 = Pe * chi * G
    J21 = -R - Omega * Pe * G
    J22 = -dc - Omega * Pe * chi * G
    return J11, J12, J21, J22

def trace_det(k, Pe, chi, R, mu, D, ks, Omega=0.0, kappa=0.0):
    """Trace T(k) and determinant D(k), Eqs. (13)-(14)."""
    J11, J12, J21, J22 = jacobian(k, Pe, chi, R, mu, D, ks, Omega, kappa)
    return J11 + J22, J11 * J22 - J12 * J21

def growth_rates(k, Pe, chi, R, mu, D, ks, Omega=0.0, kappa=0.0):
    """Both eigenvalues s1 (larger real part), s2 of the Jacobian (complex arrays)."""
    T, Det = trace_det(k, Pe, chi, R, mu, D, ks, Omega, kappa)
    disc = np.sqrt(T**2 / 4 - Det + 0j)
    return T / 2 + disc, T / 2 - disc

def growth(k, Pe, ce, lc, chi=0.8, mu=0.5, D=1000.0, Omega=0.0, kappa=0.0):
    """Leading growth rate s(k) (complex) parametrized by (Pe, chi*eps0, l_c)."""
    p = params_from_groups(ce, lc, chi, mu, D)
    return growth_rates(k, Pe, p["chi"], p["R"], p["mu"], p["D"], p["ks"], Omega, kappa)[0]

# ------------------------------------------------- adiabatic (fast-fuel) form
def screening_F(k, Pe, ce, lc):
    """F(k) = Pe/(1+k^2) [1 - ce/(1+k^2 lc^2)]; stationary instability iff F>1 (Eq. 15, Omega=0)."""
    k = np.asarray(k, dtype=float)
    return Pe / (1 + k**2) * (1 - ce / (1 + k**2 * lc**2))

def adiabatic_growth(k, Pe, ce, lc):
    """s(k) ~ k^2 [F(k) - 1], valid when fuel relaxes fast (d_c >> |s|)."""
    k = np.asarray(k, dtype=float)
    return k**2 * (screening_F(k, Pe, ce, lc) - 1)

def small_k_coefficients(Pe, ce, lc):
    """s ~ c2 k^2 + c4 k^4 : c2 = Pe(1-ce)-1 = -D_eff,  c4 = Pe[ce lc^2 - (1-ce)]."""
    return Pe * (1 - ce) - 1, Pe * (ce * lc**2 - (1 - ce))

# --------------------------------------------- exact results (Omega=0, kappa=0)
def neutral_curve(ce, lc):
    """Exact threshold Pe_a^c(chi*eps0, l_c), Eq. (16)."""
    if ce <= 1.0 / (1.0 + lc**2):
        return np.inf if ce >= 1 else 1.0 / (1.0 - ce)
    return (np.sqrt(lc**2 - 1 + ce) + np.sqrt(ce))**2 / lc**2

def onset_wavenumber(ce, lc):
    """Critical wavenumber at onset (0 for long-wave onset), App. D."""
    b = lc**2 - 1
    u = ce + np.sqrt(max(ce**2 + b * ce, 0.0))
    return 0.0 if u <= 1 else np.sqrt((u - 1) / lc**2)

def band_edges(Pe, ce, lc):
    """Exact unstable band (k_-, k_+), Eq. (17). Returns None if stable.
    k_- = 0 means the long-wave branch is unstable."""
    l2 = lc**2
    B = Pe * l2 - l2 + 1
    disc = B**2 - 4 * Pe * l2 * ce
    if disc < 0:
        return None
    up, um = (B + np.sqrt(disc)) / 2, (B - np.sqrt(disc)) / 2
    if up <= 1:
        return None
    km = np.sqrt(max(um - 1, 0.0) / l2)
    kp = np.sqrt((up - 1) / l2)
    return km, kp

def lambda_max_asymptote(Pe, ce, lc):
    """Large-l_c bound on domain size: 2 pi l_c [ce Pe/(Pe-1) - 1]^(-1/2)."""
    x = ce * Pe / (Pe - 1) - 1
    return np.inf if x <= 0 else 2 * np.pi * lc / np.sqrt(x)

def hopf_threshold(D, d0, chi=0.8, Omega=0.0):
    """Pe_a^H = (sqrt(1+D)+sqrt(d0))^2/(1-chi Omega) and k_H at that threshold, Eq. (18)."""
    if chi * Omega >= 1:
        return np.inf, np.nan
    PeH = (np.sqrt(1 + D) + np.sqrt(d0))**2 / (1 - chi * Omega)
    kH = np.sqrt(max(np.sqrt(PeH * (1 - chi * Omega) / (1 + D)) - 1, 0.0))
    return PeH, kH

def turnover_threshold_bath(kappa):
    """Fixed-bath threshold with turnover: Pe_c = (1+sqrt(kappa))^2 (App. D)."""
    return (1 + np.sqrt(kappa))**2

# ------------------------------------------------------------ classification
def classify(Pe, ce, lc, chi=0.8, mu=0.5, D=1000.0, Omega=0.0, kappa=0.0,
             kmax=4.0, nk=4000, tol=1e-9):
    """Regime from numerical eigenvalues:
    'stable', 'long-wave', 'finite-k', 'oscillatory' (Re s>0 with Im s != 0)."""
    k = np.linspace(1e-4, kmax, nk)
    s = growth(k, Pe, ce, lc, chi, mu, D, Omega, kappa)
    unstable = s.real > tol
    if not unstable.any():
        return "stable"
    if (np.abs(s.imag[unstable]) > 1e-8).all():
        return "oscillatory"
    return "long-wave" if (unstable[0] or unstable[1]) else "finite-k"

def phase_diagram(xvals, yvals, mode="Pe-ce", fixed=np.sqrt(10.0), **kw):
    """Regime map. mode 'Pe-ce': x=Pe, y=ce, fixed=l_c;  mode 'lc-ce': x=l_c, y=ce, fixed=Pe.
    Returns integer array [len(y), len(x)]: 0 stable, 1 finite-k, 2 long-wave, 3 oscillatory."""
    code = {"stable": 0, "finite-k": 1, "long-wave": 2, "oscillatory": 3}
    M = np.zeros((len(yvals), len(xvals)), dtype=int)
    for j, x in enumerate(xvals):
        for i, y in enumerate(yvals):
            try:
                if mode == "Pe-ce":
                    M[i, j] = code[classify(x, y, fixed, **kw)]
                else:
                    M[i, j] = code[classify(fixed, y, x, **kw)]
            except ValueError:
                M[i, j] = -1
    return M

def summary(Pe, ce, lc, chi=0.8, mu=0.5, D=1000.0, Omega=0.0):
    """Human-readable summary of the linear problem for one parameter set."""
    k = np.linspace(1e-4, 4, 8000)
    s = growth(k, Pe, ce, lc, chi, mu, D, Omega)
    i = s.real.argmax()
    out = dict(Pe=Pe, chi_eps0=ce, l_c=lc, regime=classify(Pe, ce, lc, chi, mu, D, Omega),
               Pe_c_exact=neutral_curve(ce, lc), long_wave_boundary=1 - 1 / Pe,
               s_max=s.real[i], k_star=k[i], lambda_star=2 * np.pi / k[i],
               band_exact=band_edges(Pe, ce, lc))
    c2, c4 = small_k_coefficients(Pe, ce, lc)
    out.update(D_eff=-c2, k4_coefficient=c4)
    return out

# ------------------------------------------------ coupled density-fuel-director
def coupled_matrix(k, phi, Pe, ce, lc, alpha=0.5, lam=0.5, Dtheta=1.0, eta_r=1.0,
                   chi=0.8, mu=0.5, D=1000.0, Omega=0.0, kappa=0.0):
    """3x3 linear operator for (drho, dc, dtheta) at wavevector k(cos phi, sin phi)
    relative to the director (Sec. II C / App. B), velocity eliminated.
    alpha  : fraction of the parallel active tension due to the anisotropic part,
             a_par(phi) = Pe[(1-alpha) + alpha cos 2phi]  (alpha in [0,1) for contractile)
    lam    : director flow-alignment parameter nu/S0
    Dtheta : orientational diffusivity K/gamma in units of D_rho
    eta_r  : shear / longitudinal viscosity ratio eta/eta_par
    Units: l_h = sqrt(eta_par/Gamma), t in l_h^2/D_rho."""
    p = params_from_groups(ce, lc, chi, mu, D)
    R, ks = p["R"], p["ks"]
    c2, s2 = np.cos(2 * phi), np.sin(2 * phi)
    apar, aperp = Pe * ((1 - alpha) + alpha * c2), -alpha * Pe * s2
    bpar, bperp = 2 * alpha * Pe * s2, 2 * alpha * Pe * c2
    Mpar, Mperp = 1 + k**2, 1 + eta_r * k**2
    # velocity = ik * V @ (drho, dc, dtheta)
    Vpar = np.array([apar, apar * chi, bpar]) / Mpar
    Vperp = np.array([aperp, aperp * chi, bperp]) / Mperp
    J = np.zeros((3, 3))
    J[0] = k**2 * Vpar; J[0, 0] -= k**2 + kappa                     # -ik v_par = k^2 Vpar
    J[1] = -Omega * k**2 * (apar * Vpar + aperp * Vperp) / Pe        # Omega ik (a.v)/Pe
    J[1, 0] -= R; J[1, 1] -= D * k**2 + p["d0"]
    J[2] = -0.5 * k**2 * ((1 + lam * c2) * Vperp + lam * s2 * Vpar)  # (ik/2)[...]
    J[2, 2] -= Dtheta * k**2
    return J

def coupled_max_growth(Pe, ce, lc, ks_grid=None, phis=None, **kw):
    """max over k and phi of Re s for the coupled problem; returns (smax, k*, phi*)."""
    ks_grid = np.linspace(1e-3, 3, 300) if ks_grid is None else ks_grid
    phis = np.linspace(0, np.pi / 2, 31) if phis is None else phis
    best = (-np.inf, np.nan, np.nan)
    for ph in phis:
        for k in ks_grid:
            s = np.linalg.eigvals(coupled_matrix(k, ph, Pe, ce, lc, **kw)).real.max()
            if s > best[0]:
                best = (s, k, ph)
    return best

def splay_threshold(alpha=0.5, lam=0.5, Dtheta=1.0):
    """Long-wave splay threshold of the director mode at phi=pi/2 (fuel-blind):
    Pe_splay = Dtheta / [(1-lam) alpha]  (for lam<1)."""
    return np.inf if lam >= 1 else Dtheta / ((1 - lam) * alpha)

def coupled_matrices(k, phi, Pe, ce, lc, alpha=0.5, lam=0.5, Dtheta=1.0, eta_r=1.0,
                     chi=0.8, mu=0.5, D=1000.0, Omega=0.0, kappa=0.0):
    """Vectorized coupled_matrix: k, phi broadcastable arrays -> (..., 3, 3)."""
    p = params_from_groups(ce, lc, chi, mu, D)
    k, phi = np.broadcast_arrays(np.asarray(k, float), np.asarray(phi, float))
    c2, s2 = np.cos(2 * phi), np.sin(2 * phi)
    apar, aperp = Pe * ((1 - alpha) + alpha * c2), -alpha * Pe * s2
    bpar, bperp = 2 * alpha * Pe * s2, 2 * alpha * Pe * c2
    Mpar, Mperp = 1 + k**2, 1 + eta_r * k**2
    Vpar = np.stack([apar, apar * chi, bpar], -1) / Mpar[..., None]
    Vperp = np.stack([aperp, aperp * chi, bperp], -1) / Mperp[..., None]
    k2 = (k**2)[..., None]
    J = np.zeros(k.shape + (3, 3))
    J[..., 0, :] = k2 * Vpar; J[..., 0, 0] -= k**2 + kappa
    J[..., 1, :] = -Omega * k2 * (apar[..., None] * Vpar + aperp[..., None] * Vperp) / Pe
    J[..., 1, 0] -= p["R"]; J[..., 1, 1] -= D * k**2 + p["d0"]
    J[..., 2, :] = -0.5 * k2 * ((1 + lam * c2)[..., None] * Vperp + (lam * s2)[..., None] * Vpar)
    J[..., 2, 2] -= Dtheta * k**2
    return J

def coupled_growth_map(Pe, ce, lc, nk=150, nphi=31, kmax=3.0, **kw):
    """Re s_max(k, phi) on a grid; returns (k, phi, S[nphi, nk])."""
    k = np.linspace(1e-3, kmax, nk); phi = np.linspace(0, np.pi / 2, nphi)
    K, P = np.meshgrid(k, phi)
    S = np.linalg.eigvals(coupled_matrices(K, P, Pe, ce, lc, **kw)).real.max(-1)
    return k, phi, S
