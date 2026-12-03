"""Common figure style (vector PDF, TrueType fonts)."""
import matplotlib as mpl

C = ['#1b4f72', '#c0392b', '#d68910', '#1e8449', '#7d3c98', '#555555']

def set_style():
    mpl.rcParams.update({
        'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'cm',
        'font.size': 8, 'axes.labelsize': 8.5, 'axes.titlesize': 8.5, 'legend.fontsize': 6.8,
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.linewidth': 0.6,
        'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.direction': 'in',
        'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
        'lines.linewidth': 1.2, 'savefig.dpi': 600, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'figure.dpi': 150, 'legend.frameon': False})

def lab(ax, s, x=-0.2, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9.5, fontweight='bold', va='bottom')
