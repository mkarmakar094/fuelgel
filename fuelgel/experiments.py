"""Physical-unit helpers: rate form of the criterion and screening length.

For shared Michaelis-Menten kinetics of stress and hydrolysis (chi = chi_m):
    chi*eps0 = r_c/(k_s + r_c),   fuel-limited (long waves screened) iff r_c > (Pe_a - 1) k_s
with r_c = d r_0/dc = chi r_0/c_0.
"""
import numpy as np

def consumption_rate(r0, c0, chi):
    """r_c = chi r_0 / c_0  [1/s]; r0 and c0 in the same concentration units."""
    return chi * r0 / c0

def chi_eps_from_rates(rc, ks, chi_over_chim=1.0):
    return chi_over_chim * rc / (ks + rc)

def is_fuel_limited(rc, ks, Pe):
    return rc > (Pe - 1.0) * ks

def screening_length(Dc, ks, rc=0.0):
    """l_c = sqrt(D_c/(k_s + r_c)); D_c in um^2/s, rates in 1/s -> um."""
    return np.sqrt(Dc / (ks + rc))

def michaelis_chi(c0, KM):
    return KM / (c0 + KM)
