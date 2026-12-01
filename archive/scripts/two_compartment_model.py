"""Shared CA1 model + analysis for the Ceballos et al. 2025 figure notebooks.

The kernel, parameter table, spike detection and SS/BS split are copied verbatim from
Ceballos2025_Replication.ipynb (sections 2-3), where the kernel is validated against the
authors' HHca class (derivatives at 200 random states; 500 ms run with identical spike times).
Re-run that notebook's validate() if this file is ever edited.

Additions for Figs 4-7 (not in the replication notebook):
  band_phase, ppc (the paper's PLS), cohens_d, quiet_intervals.
"""
from pathlib import Path

import numpy as np
from numba import njit
from scipy.signal import butter, find_peaks, hilbert, sosfiltfilt

# ---------------------------------------------------------------------------
# Parameters (authors' HHca defaults + optional dendrite)
# ---------------------------------------------------------------------------
PARAMS = {
    "C": 1.0, "Gl": 0.05, "Vl": -70.0, "Iapp": 0.0,
    "Gna": 35.0, "Gnap": 0.3, "Vna": 55.0, "thetam": -30.0, "deltam": 9.5, "thetah": -45.0, "deltah": -7.0,
    "thetaht": -40.5, "deltaht": -6.0, "thetap": -47.0, "deltap": 3.0,
    "Gkdr": 6.0, "Vk": -90.0, "thetan": -35.0, "deltan": 10.0, "thetant": -27.0, "deltant": -15.0,
    "Ga": 1.4, "thetaa": -50.0, "deltaa": 20.0, "thetab": -80.0, "deltab": -6.0, "taub": 15.0,
    "Gm": 1.0, "thetaz": -39.0, "deltaz": 5.0, "tauz": 75.0,
    "Gca": 0.0, "Vca": 120.0, "thetar": -20.0, "deltar": 10.0, "taur": 1.0, "nu": 0.13, "tauca": 13.0,
    "Gc": 10.0, "Gsahp": 5.0, "thetac": -30.0, "deltac": 7.0, "tauc": 2.0, "ac": 6.0, "aq": 2.0, "tauq": 450.0,
    "gac": 0.0, "gLd": 0.04, "Cd": 1.0, "Gh": 0.0, "Eh": -32.9, "thetahd": -84.0, "deltahd": 10.2,
    "tau_mode": 0.0, "tau_h": 50.0, "D": 0.0, "Dz": 0.0,
}
NAMES = list(PARAMS)
ALIASES = {"Gkbar": "Gkdr"}

# One-compartment Fig 2 setup (replication notebook section 6): fitted sine, DC 0, noise D 0.1.
FIG2 = dict(Gnap=0.3, Gkdr=6.0, D=0.1)
F2_A, F2_DC = 9.5, 0.0

# Two-compartment "Attempt 10" joint fit to Fig 3 C-E (replication notebook section 7).
A10 = dict(gac=0.2, Gnap=0.93, Gkdr=5.86, Gh=8.46, thetap=-35.7, Gm=2.35, Ga=1.72, Gc=9.19, Gsahp=8.72,
           Gca=0.17, Gl=0.039, gLd=0.022, Eh=-43.9, Iapp=4.06, D=6.29, Dz=9.6e-6)
F3_DC, F3_AMP = 4.79, 9.55          # dendritic DC and single-sine amplitude for Fig 3


def param_vector(**over):
    p = dict(PARAMS)
    for k, v in over.items():
        k = ALIASES.get(k, k)
        if k not in p:
            raise KeyError(f"Unknown parameter {k}")
        p[k] = float(v)
    return np.array([p[k] for k in NAMES]), p


# ---------------------------------------------------------------------------
# Compiled RK4 kernel
# ---------------------------------------------------------------------------
@njit(cache=True)
def _sig(v, th, de):
    return 1.0 / (1.0 + np.exp(-(v - th) / de))


@njit(cache=True, error_model="numpy")
def _rhs(y, p, Is, Id, out):
    v, h, n, b, z, r, c, Ca, q, vd, hd = y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7], y[8], y[9], y[10]
    i_ca = p[31] * r * r * (v - p[32])
    i_ax = p[46] * (v - vd)
    ion = (p[1] * (v - p[2]) + p[4] * _sig(v, p[7], p[8]) ** 3 * h * (v - p[6]) + p[5] * _sig(v, p[13], p[14]) * (v - p[6])
           + p[15] * n ** 4 * (v - p[16]) + p[21] * _sig(v, p[22], p[23]) ** 3 * b * (v - p[16]) + p[27] * z * (v - p[16])
           + i_ca + p[38] * (1.0 / (1.0 + p[43] / Ca)) * c * (v - p[16]) + p[39] * q * (v - p[16]))
    out[0] = (p[3] + Is - ion - i_ax) / p[0]
    out[1] = (_sig(v, p[9], p[10]) - h) / (0.1 + 0.75 * _sig(v, p[11], p[12]))
    out[2] = (_sig(v, p[17], p[18]) - n) / (0.1 + 0.5 * _sig(v, p[19], p[20]))
    out[3] = (_sig(v, p[24], p[25]) - b) / p[26]
    out[4] = (_sig(v, p[28], p[29]) - z) / p[30]
    out[5] = (_sig(v, p[33], p[34]) - r) / p[35]
    out[6] = (_sig(v, p[40], p[41]) - c) / p[42]
    out[7] = -p[36] * i_ca - Ca / p[37]
    out[8] = (1.0 / (1.0 + p[44] ** 4 / Ca ** 4) - q) / p[45]
    out[9] = (Id - p[47] * (vd - p[2]) - p[49] * hd * (vd - p[50]) + i_ax) / p[48]
    if p[53] == 0.0:
        tau = 1.0 / (np.exp(-17.9 - 0.116 * vd) + np.exp(-1.84 + 0.09 * vd)) + 0.1
    elif p[53] == 1.0:
        tau = 1.0 / (np.exp(-17.9 + 0.116 * vd) + np.exp(-1.84 + 0.09 * vd)) + 0.1
    else:
        tau = p[54]
    out[10] = (1.0 / (1.0 + np.exp((vd - p[51]) / p[52])) - hd) / tau


@njit(cache=True, error_model="numpy")
def _integrate(y0, p, Is, Id, dt, seed):
    np.random.seed(seed)
    ns = Is.shape[0]
    Y = np.empty((ns + 1, 11)); Y[0] = y0
    y = y0.copy(); a = np.empty(11)
    k1 = np.empty(11); k2 = np.empty(11); k3 = np.empty(11); k4 = np.empty(11)
    sq, sqz = np.sqrt(2.0 * p[55] * dt), np.sqrt(2.0 * p[56] * dt)
    for i in range(ns):
        _rhs(y, p, Is[i], Id[i], k1)
        for j in range(11): a[j] = y[j] + 0.5 * dt * k1[j]
        _rhs(a, p, Is[i], Id[i], k2)
        for j in range(11): a[j] = y[j] + 0.5 * dt * k2[j]
        _rhs(a, p, Is[i], Id[i], k3)
        for j in range(11): a[j] = y[j] + dt * k3[j]
        _rhs(a, p, Is[i], Id[i], k4)
        for j in range(11): y[j] += dt * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j]) / 6.0
        if p[55] > 0.0: y[0] += np.random.randn() * sq
        if p[56] > 0.0:
            y[4] += np.random.randn() * sqz
            if y[4] < 0.0: y[4] = 0.0
        Y[i + 1] = y
    return Y


def simulate(I_soma, I_dend=None, dt=0.025, seed=0, V0=-72.0, **model):
    """Run from the HHca start (V -72, soma gates 0, Ca 1e-4). Inputs are held constant over each step.
    Returns time (ms), V_soma, V_dend, full state array."""
    I_soma = np.asarray(I_soma, float)
    I_dend = np.zeros_like(I_soma) if I_dend is None else np.asarray(I_dend, float)
    pv, p = param_vector(**model)
    y0 = np.zeros(11); y0[0] = y0[9] = V0; y0[7] = 1e-4
    y0[10] = 1.0 / (1.0 + np.exp((V0 - p["thetahd"]) / p["deltahd"]))
    Y = _integrate(y0, pv, I_soma, I_dend, dt, int(seed))
    return np.arange(Y.shape[0]) * dt, Y[:, 0], Y[:, 9], Y


# ---------------------------------------------------------------------------
# Spike analysis (paper Methods + authors' code)
# ---------------------------------------------------------------------------
def spikes(t, v):
    pk, _ = find_peaks(v, height=0)
    return t[pk]


def rate_cv(t, v, t0=None, t1=None):
    t0 = t[0] if t0 is None else t0; t1 = t[-1] if t1 is None else t1
    s = spikes(t, v); s = s[(s >= t0) & (s < t1)]
    isi = np.diff(s)
    cv = float(np.std(isi) / np.mean(isi)) if len(isi) >= 2 else np.nan
    return len(s) / ((t1 - t0) / 1000.0), cv


def ss_bs(s, isi_burst=14.0):
    """Split spike times into single spikes, burst-first spikes, and the number of spikes inside bursts."""
    s = np.asarray(s)
    if len(s) < 2: return s, np.array([]), 0
    close = np.diff(s) < isi_burst
    inb = np.r_[close, False] | np.r_[False, close]
    return s[~inb], s[inb & np.r_[True, ~close]], int(inb.sum())


def sine(t, f, A, dc=0.0):
    """Sinusoidal current with the authors' phase convention (starts at its trough)."""
    return dc + A * np.sin(2 * np.pi * f * t / 1000.0 + 1.5 * np.pi)


# ---------------------------------------------------------------------------
# Additions for Figs 4-7
# ---------------------------------------------------------------------------
THETA_BAND, GAMMA_BAND = (3.0, 12.0), (30.0, 100.0)


def band_phase(x, dt_ms, band, order=3):
    """Instantaneous phase (rad) of x band-passed to `band` Hz (zero-phase Butterworth + Hilbert).
    Second-order sections: a 3-12 Hz band at fs = 40 kHz is numerically unstable in (b, a) form."""
    fs = 1000.0 / dt_ms
    sos = butter(order, [band[0], band[1]], btype="band", fs=fs, output="sos")
    return np.angle(hilbert(sosfiltfilt(sos, x)))


def ppc(phases):
    """Paper's phase-locking statistic: PLS = (N * PLV^2 - 1) / (N - 1)  (Vinck 2010 pairwise phase consistency).
    Unbiased by N, so SS and BS with different counts are comparable. NaN if fewer than 2 spikes."""
    ph = np.asarray(phases)
    n = len(ph)
    if n < 2: return np.nan
    plv = np.abs(np.mean(np.exp(1j * ph)))
    return (n * plv ** 2 - 1.0) / (n - 1.0)


def cohens_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2: return np.nan
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / sp if sp > 0 else np.nan


def quiet_intervals(s, isi_burst=14.0):
    """Quiet interval preceding each SS and each burst (Methods: from the last spike of any kind
    to the next single spike or burst-first spike). The first event of the train has no interval."""
    s = np.asarray(s)
    ss, bs, _ = ss_bs(s, isi_burst)
    def pre(ev):
        idx = np.searchsorted(s, ev)              # position of each event in the full train
        ok = idx > 0
        return ev[ok] - s[idx[ok] - 1]
    return pre(ss), pre(bs)


def interval_probability(intervals, bins):
    """Probability density (per ms) of quiet intervals for one event type, as in Figs 6-7 D-F.
    Each type is normalised on its own, so the SS and BS curves each integrate to 1."""
    x = np.asarray(intervals)
    if len(x) == 0: return np.full(len(bins) - 1, np.nan)
    h, _ = np.histogram(x, bins=bins)
    return h / (len(x) * np.diff(bins))


# ---------------------------------------------------------------------------
# Figs 4, 6, 7 · two-compartment oscillatory runs (Attempt 10 model)
# ---------------------------------------------------------------------------
# Input goes to the dendrite. Table 1 lists theta 1 and gamma 2 µA/cm² (gamma larger). With the Attempt 10
# fit that ratio makes the model burst on gamma cycles (BS ~18/s, gamma PLS ~0.75), unlike Fig 4B where the
# cell bursts once per theta cycle. Defaults below are theta-dominant (theta = Fig 3 amplitude, gamma half
# of it) with dendritic DC lowered to 2.0 so BS ~10/s. This is a fitted choice, not the published value.
F4_STIM = dict(theta_amp=9.55, gamma_amp=4.78, dc=2.0, f_theta=10.0, f_gamma=40.0)
OSC_DT, OSC_T, OSC_WARM = 0.025, 5000.0, 1000.0      # 1 s warm-up, 4 s analysed (paper: 4 s)
OSC_PANELS = {"Gnap": [0.0, 0.5, 1.5], "Gkdr": [0.0, 5.0, 10.0], "Gh": [0.0, 2.0, 5.0]}


def osc_input(kind, stim=None, dt=OSC_DT, T=OSC_T, warm=OSC_WARM):
    """Dendritic current for kind in {'theta_gamma', 'theta', 'gamma'}; zero during warm-up."""
    st = {**F4_STIM, **(stim or {})}
    t = np.arange(0.0, T, dt); tt = t - warm
    I = np.full_like(t, st["dc"])
    if kind in ("theta_gamma", "theta"): I += sine(tt, st["f_theta"], st["theta_amp"])
    if kind in ("theta_gamma", "gamma"): I += sine(tt, st["f_gamma"], st["gamma_amp"])
    I[t < warm] = 0.0
    return t, I


def osc_spikes(kind, seed, stim=None, **g):
    """Somatic spike times (ms, >= warm-up) for one two-compartment run. Picklable for process pools."""
    t, Id = osc_input(kind, stim)
    tt, v, _, _ = simulate(np.zeros_like(t), Id, dt=OSC_DT, seed=seed, **{**A10, **g})
    s = spikes(tt, v)
    return s[s >= OSC_WARM]


def _osc_job(args):
    kind, seed, stim, g = args
    return osc_spikes(kind, seed, stim, **g)


def osc_trains(kind, conditions, seeds, out: Path, stim=None, workers=None, refresh=False):
    """Spike trains for {(par, value): [train per seed]}, cached in out/osc_<kind>_<hash>.npz.
    The cache key covers kind, stimulus, A10 parameters, conditions and seeds, so Fig 4 and Fig 6
    share runs automatically and any change to the setup forces a re-run."""
    import hashlib, json
    from concurrent.futures import ProcessPoolExecutor
    st = {**F4_STIM, **(stim or {})}
    key = json.dumps([kind, st, A10, [list(c) for c in conditions], list(seeds), OSC_T, OSC_WARM, OSC_DT], sort_keys=True)
    path = Path(out) / f"osc_{kind}_{hashlib.sha1(key.encode()).hexdigest()[:10]}.npz"
    if path.exists() and not refresh:
        z = np.load(path)
        return {c: [z[f"{c[0]}_{c[1]:g}_{s}"] for s in seeds] for c in conditions}, path
    jobs = [(kind, s, st, {c[0]: c[1]}) for c in conditions for s in seeds]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_osc_job, jobs))
    trains, k = {}, 0
    for c in conditions:
        trains[c] = res[k:k + len(seeds)]; k += len(seeds)
    Path(out).mkdir(parents=True, exist_ok=True)
    np.savez(path, **{f"{c[0]}_{c[1]:g}_{s}": tr for c in conditions for s, tr in zip(seeds, trains[c])})
    return trains, path


# ---------------------------------------------------------------------------
# Fig 2 · firing-rate resonance (one compartment)
# ---------------------------------------------------------------------------
def fig2_rate_cv(gnap, gkdr, f, seed=0, record=False):
    """(rate Hz, CV) for the Fig 2 setup: soma sine F2_A on F2_DC from t = 0, 2 s, D 0.1, whole run analysed.
    record=True returns (t, v) instead."""
    t = np.arange(0.0, 2000.0, 0.025)
    tt, v, _, _ = simulate(sine(t, f, F2_A, F2_DC), dt=0.025, seed=seed, **{**FIG2, "Gnap": gnap, "Gkdr": gkdr})
    return (tt, v) if record else rate_cv(tt, v)


def _fig2_job(args):
    return fig2_rate_cv(*args)


# ---------------------------------------------------------------------------
# Fig 5 · SS / BS rate vs conductance and input frequency
# ---------------------------------------------------------------------------
def fig5_rates(par, val, f, seed=0, model="one"):
    """(SS rate, BS event rate) in Hz for one single-sine run.
    model='one': Fig 2 setup (soma, 2 s, amplitude F2_A, DC F2_DC, D 0.1, G_NaP 0.3, G_Kdr 6), whole run analysed.
    model='two': Fig 3 setup (Attempt 10, dendritic sine F3_AMP on DC F3_DC, 1 s warm-up, 4 s analysed)."""
    if model == "one":
        t = np.arange(0.0, 2000.0, 0.025)
        tt, v, _, _ = simulate(sine(t, f, F2_A, F2_DC), dt=0.025, seed=seed, **{**FIG2, par: val})
        s, dur = spikes(tt, v), 2.0
    else:
        t = np.arange(0.0, 5000.0, 0.025)
        Id = np.where(t >= 1000, F3_DC + sine(t - 1000, f, F3_AMP), 0.0)
        tt, v, _, _ = simulate(np.zeros_like(t), Id, dt=0.025, seed=seed, **{**A10, par: val})
        s = spikes(tt, v); s, dur = s[s >= 1000], 4.0
    ss, bs, _ = ss_bs(s)
    return len(ss) / dur, len(bs) / dur


def _fig5_job(args):
    return fig5_rates(*args)


# ---------------------------------------------------------------------------
# Plot style shared by the figure notebooks
# ---------------------------------------------------------------------------
STYLE = {"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
         "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42}


def _rocket():
    """The paper's heatmap colormap (seaborn "rocket"), rebuilt from its key colours so seaborn isn't needed."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("rocket", ["#03051A", "#4C1D4B", "#A11A5B", "#E83F3F", "#F69C73", "#FAEBDD"])


ROCKET = _rocket()


def savefig(fig, out: Path, name):
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png"); fig.savefig(out / f"{name}.pdf")
    plt.show(); plt.close(fig)
