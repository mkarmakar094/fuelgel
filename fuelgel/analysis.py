"""Small analysis helpers."""
import numpy as np
from scipy.signal import find_peaks

def count_foci(rho, prominence=0.2):
    """Number of density peaks (contractile foci) in a 1D periodic profile."""
    return len(find_peaks(np.asarray(rho), prominence=prominence)[0])

def foci_vs_time(rho_tx, prominence=0.2):
    return np.array([count_foci(r, prominence) for r in rho_tx])

def dominant_angular_frequency(t, signal):
    """Angular frequency of the largest Fourier peak of a (uniformly sampled) signal."""
    s = np.asarray(signal) - np.mean(signal)
    F = np.abs(np.fft.rfft(s)); fr = np.fft.rfftfreq(len(s), t[1] - t[0])
    return 2 * np.pi * fr[F[1:].argmax() + 1]
