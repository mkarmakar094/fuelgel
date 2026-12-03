"""fuelgel: fuel-limited active gels.

Reproduces all analytical and numerical results of
M. Karmakar, "Fuel-limited active gels: Finite ATP supply screens contractile
collapse and bounds the cost of active flow".

Modules
-------
linear      : dispersion relation, exact neutral curve, band edges, Hopf threshold,
              regime classification and phase diagrams        (Secs. III, App. C-E)
cortex1d    : pseudo-spectral solver of the reduced 1D model, Eqs. (11)  (Sec. IV)
channel     : spontaneous-flow channel model, Eqs. (19), and amplitude equation (20)
              (Sec. V, App. F)
analysis    : foci counting, frequencies, helpers
experiments : rate form of the criterion, r_c > (Pe_a-1) k_s, screening length
plotting    : common figure style
"""
from . import linear, cortex1d, channel, analysis, experiments
__all__ = ["linear", "cortex1d", "channel", "analysis", "experiments"]
__version__ = "1.0.0"
