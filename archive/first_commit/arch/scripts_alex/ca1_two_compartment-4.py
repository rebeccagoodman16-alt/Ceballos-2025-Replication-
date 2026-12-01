#!/usr/bin/env python3
"""
Two-compartment (soma + dendrite) CA1 pyramidal cell model
==========================================================

Extends the one-compartment model of

    Ceballos, Chadly, Lowet & Pena (2025) "Interleaved single and bursting
    spiking resonance in neurons", PLOS Comput Biol 21(5): e1013126
    (one-compartment code: github.com/rodrigo-pena-lab/interleaved_resonance,
    itself the Golomb et al. 2006 CA1 model)

to two compartments and reproduces Fig 3 (single-spike / burst firing-rate
resonance) and Fig 4 (phase locking to theta and gamma).

Every channel exists in BOTH compartments:
    leak, I_NaT, I_NaP, I_Kdr, I_KA, I_KM, I_HCa, I_fKCa, I_sKCa, I_h
(each compartment also has its own Ca2+ pool).  Each maximal conductance is a
pair (soma, dendrite).  The default layout is the paper's: all spiking / K /
Ca channels in the soma, I_h in the dendrite.  Any other layout, the original
one-compartment model (g_c = 0), Fig 3 and Fig 4 are all obtained by changing
entries of the parameter dictionary only -- there is one model and one
simulator, see FIG3 / FIG4 below.

Equations (current densities, uA/cm2;  x = s (soma) or d (dendrite)):

    C dVs/dt = -I_ion,s + g_c      (Vd - Vs) + I_dc,s + w_s I_sin(t) + noise
    C dVd/dt = -I_ion,d + g_c/rho  (Vs - Vd) + I_dc,d + w_d I_sin(t) + noise

    I_ion = gL(V-EL) + gNaT m_inf^3 h (V-ENa) + gNaP p_inf (V-ENa)
          + gKdr n^4 (V-EK) + gKA a_inf^3 b (V-EK) + gKM z (V-EK)
          + gHCa r^2 (V-ECa) + gfKCa d_inf(Ca) c (V-EK) + gsKCa q (V-EK)
          + gh t (V-Eh)
    dx/dt = (x_inf(V) - x)/tau_x(V),   x_inf = 1/(1+exp(-(V-theta_x)/sigma_x))
    dCa/dt = -nu I_HCa - Ca/tau_Ca

Usage
-----
    python ca1_two_compartment.py --fig 3          # Fig 3
    python ca1_two_compartment.py --fig 4          # Fig 4
    python ca1_two_compartment.py --fig both
    python ca1_two_compartment.py --fig 3 --quick  # coarse/fast preview
Requires numpy, scipy, matplotlib.
"""
import argparse
import time

import numpy as np

# ----------------------------------------------------------------------------
# 1. PARAMETERS  (pairs are (soma, dendrite))
# ----------------------------------------------------------------------------
# Source tags:  [T1] paper Table 1 / Methods     [code] authors' published code
#               [fig] paper figure captions      [fit] fitted here to the curves
#                                                      of the published Fig 3
PARAMS = dict(
    # passive
    C=1.0,                    # uF/cm2                                    [T1]
    E_L=-70.0, E_Na=55.0, E_K=-90.0, E_Ca=120.0,   # mV                   [T1]
    E_h=-18.4,                # mV. Table 1 prints I_h with (V - V_K); a
                              # hyperpolarisation-activated current with
                              # E = -90 mV silences the cell, so a mixed-
                              # cation reversal is used.                  [fit]
    # maximal conductances, mS/cm2 : (soma, dendrite)
    g_L=(0.0191, 0.0166),     # Table 1: 0.04                             [fit]
    g_NaT=(102.8, 0.0),       # Table 1: 35                               [fit]
    g_NaP=(0.93, 0.0),        #                                           [fig]
    g_Kdr=(5.86, 0.0),        #                                           [fig]
    g_KA=(2.25, 0.0),         # Table 1: 2.8                              [fit]
    g_KM=(7.45, 0.0),         # Table 1: 2.4                              [fit]
    g_HCa=(0.116, 0.0),       # Table 1: 0.17                             [fit]
    g_fKCa=(10.97, 0.0),      # Table 1: 9.05                             [fit]
    g_sKCa=(1.23, 0.0),       # Table 1: 2.8                              [fit]
    g_h=(0.0, 8.46),          # dendritic I_h                             [fig]
    # coupling
    g_c=0.494,                # axial conductance, mS/cm2 (0 -> 1 compartment);
                              # Table 1: 0.2                              [fit]
    rho=0.473,                # dendrite/soma area ratio: the dendrite sees
                              # g_c/rho                                   [fit]
    # gating: half-activation theta (mV), slope sigma (mV), time constants (ms)
    th_m=-30.0, s_m=9.5,                                   # NaT act.      [T1]
    th_h=-45.0, s_h=-7.0, th_ht=-40.5, s_ht=-6.0,          # NaT inact.    [T1][code]
    tau_h0=0.1, tau_h1=0.75,  # tau_h = tau_h0 + tau_h1 * sig(V; th_ht, s_ht)  [code]
    th_p=-37.36, s_p=1.43,    # NaP. Table 1: -35 / 3 mV, authors' code:
                              # -47 / 3 mV.                               [fit]
    tau_n0=0.1, tau_n1=0.5,   # tau_n = tau_n0 + tau_n1 * sig(V; th_nt, s_nt)  [code]
    th_n=-34.83, s_n=10.0, th_nt=-27.0, s_nt=-15.0,        # Kdr; Table 1 th_n -35 [fit]
    th_a=-50.0, s_a=20.0,                                  # KA act.       [T1]
    th_b=-80.0, s_b=-6.0, tau_b=14.94,                     # KA inact.; Table 1 tau_b 15 [fit]
    th_z=-36.96, s_z=5.0,                                  # KM; Table 1 th_z -39 [fit]
    tau_z=57.7,               # KM time constant; Table 1: 75 ms          [fit]
    th_r=-20.0, s_r=10.0, tau_r=1.0,                       # HCa           [code]
    th_c=-30.0, s_c=7.0, tau_c=2.0, a_c=6.0,               # fKCa          [code]
    a_q=2.0, tau_q=450.0,                                  # sKCa          [T1]
    nu=0.13, tau_Ca=13.0,                                  # Ca pool       [T1]
    th_t=-84.0, s_t=-10.2,    # I_h (opens with hyperpolarisation)         [T1]
    tau_t_a=(-17.9, 0.116),   # tau_t = 1/(exp(a0+a1 V)+exp(b0+b1 V)) + tau0 [T1]
    tau_t_b=(-1.84, 0.09),
    tau_t_0=0.1,
    # stimulus
    I_dc=(11.41, 0.0),        # constant current, uA/cm2                   [fit]
    sines=((6.32, 40.0, 0.0),),  # sinusoids: (amplitude uA/cm2, freq Hz, phase rad)
    stim_w=(0.364, 0.636),    # share of the sinusoid into (soma, dendrite) [fit]
    D=(20.0, 20.0),           # white-noise intensity, dV += sqrt(2 D dt) xi [fit]
    sigma_ou=(0.0, 0.0),      # coloured (Ornstein-Uhlenbeck) noise current, SD uA/cm2
    tau_ou=5.0,               # its correlation time, ms
    # numerics
    T=4500.0,                 # ms simulated
    t_skip=500.0,             # ms discarded -> 4 s analysed, as in the paper
    dt=0.05,                  # ms, RK4 (+ Euler-Maruyama noise, as authors' code)
    seed=1,
    # spike analysis
    isi_burst=14.0,           # ms: ISI < 14 ms -> burst                   [T1]
    v_spike=-10.0,            # mV: upward crossing = spike
    v_rearm=-30.0,            # mV: must fall below before the next spike
    spike_mode="threshold",   # "threshold": cross v_spike, re-arm below v_rearm.
                              # "prominence": a spike is a rise of >= spike_rise
                              # mV from the preceding trough to above v_floor;
                              # re-arm after a fall of spike_drop mV from the
                              # peak.  Needed for spikelets riding on a plateau.
    v_floor=-40.0, spike_rise=12.0, spike_drop=10.0,
)

# ---- the two figures are nothing but re-parametrisations of PARAMS ----------
FIG3 = dict(I_dc=(11.41, 0.0))               # + one sinusoid, 10..90 Hz
FIG3_AMP = 6.32
FIG3_FREQS = np.arange(10.0, 96.0, 5.0)     # grid for panels F-I
FIG4 = dict(I_dc=(3.0, 0.0),                 # theta + gamma together
            sines=((8.0, 10.0, 0.0), (4.0, 40.0, 0.0)))

# ---- alternative cell: fitted to the example VOLTAGE TRACES (Fig 3B, 4B) ----
# Starts from the paper's Table 1 channel values; sodium/potassium kinetics,
# A-current and adaptation currents fitted so that bursts look like the
# published traces (spike + spikelets on a plateau).  Select with --cell trace.
TRACE_CELL = dict(
        spike_mode="prominence",
        g_L=(0.04, 0.04),
        g_NaT=(19.98, 0),
        g_NaP=(0.93, 0),
        g_Kdr=(5.86, 0),
        g_KA=(7.213, 0),
        g_KM=(4.341, 0),
        g_HCa=(0.17, 0),
        g_fKCa=(13.56, 0),
        g_sKCa=(3.795, 0),
        g_h=(0, 8.46),
        g_c=0.2,
        rho=1,
        th_p=-47.95,
        s_p=4.704,
        E_h=-30,
        tau_z=75,
        th_z=-39,
        tau_b=4.317,
        th_n=-35,
        stim_w=(1, 0),
        D=(3.037, 3.037),
        sigma_ou=(0, 0),
        th_h=-38.22,
        tau_h1=0.4412,
        tau_n1=0.8192,
        th_b=-72.67)
TRACE_FIG3 = dict(I_dc=(-9.999, 0.0))
TRACE_FIG3_AMP = 17.85
TRACE_FIG4 = dict(I_dc=(-9.999, 0.0), sines=((6.385, 10.0, 0.0), (10.51, 40.0, 0.0)))


def use_cell(name):
    """Switch the module to one of the two fitted cells ('rates' or 'trace')."""
    global FIG3, FIG3_AMP, FIG4
    if name == "trace":
        PARAMS.update(TRACE_CELL)
        PARAMS["sines"] = ((TRACE_FIG3_AMP, 40.0, 0.0),)
        FIG3, FIG3_AMP, FIG4 = dict(TRACE_FIG3), TRACE_FIG3_AMP, dict(TRACE_FIG4)


# conductance values of panels C-E, and ranges of panels G-I
PANEL_VALUES = {"NaP": [0.0, 0.5, 1.5], "Kdr": [0.0, 5.0, 10.0], "h": [0.0, 2.0, 5.0]}
SWEEP_VALUES = {"NaP": np.round(np.arange(0.0, 1.51, 0.1), 2),
                "Kdr": np.arange(5.0, 15.1, 1.0),
                "h": np.arange(0.0, 9.1, 1.0)}
CHANNELS = ["L", "NaT", "NaP", "Kdr", "KA", "KM", "HCa", "fKCa", "sKCa", "h"]
LABEL = {"NaP": r"$G_{NaP}$", "Kdr": r"$G_{Kdr}$", "h": r"$G_{h}$"}


def set_g(channel, value):
    """Re-parametrisation helper: change one conductance where it lives."""
    return {"g_h": (0.0, value)} if channel == "h" else {"g_" + channel: (value, 0.0)}


# ----------------------------------------------------------------------------
# 1b. PAPER DATA AND AXES  (digitised from the published Fig 3, journal.pcbi.1013126.g003)
# ----------------------------------------------------------------------------
nan = float("nan")
PAPER_FREQS = np.arange(10.0, 91.0, 10.0)       # the paper's curves have 10 Hz steps
PAPER = {   # panel -> three curves in legend order (blue, orange, green); nan = not readable
    "C1": [[3.4, 3.8, 4.5, 5.5, 6.8, 7.4, 5.5, 2.9, nan],
           [4.5, 4.4, 5, 6.2, 7.3, 6.3, 4.2, 2.4, nan],
           [6.8, 9, 11.5, 12.9, 12.8, 11, 8.7, 8.5, nan]],
    "C2": [[19.5, 24, 29.9, 33.3, 30.1, 23.3, 18.6, 16.5, nan],
           [22, 26.9, 33.1, 35.7, 32.1, 25.8, 20.1, 17.2, nan],
           [8.4, 7.4, 6.7, 7.7, 8.6, 9.6, 10.6, 10.1, nan]],
    "D1": [[10, 11.3, 12.9, 15.4, 17.1, 17.7, 17.1, 16.1, 16.2],
           [nan, 6.1, 7.6, 9.5, 10.5, 10.8, 9.9, 7.6, 5.9],
           [5.1, 4.3, 4.3, 5.2, 6.7, 6.1, 3.8, 1.8, nan]],
    "D2": [[6.2, 6, 6.4, 6.2, 6.2, 5.8, 5.9, 6.5, 6.6],
           [16.9, 19.7, 23, 24.7, 25, 24.5, 22.7, 21.1, 20.8],
           [22.4, 27.9, 33.6, 33.8, 27.7, 21.2, 17.4, 16.2, nan]],
    "E1": [[1.9, 2.9, 5.1, 6.9, 8.3, 9.6, 8.5, 5.8, 4.7],
           [1.6, 3.2, 5.4, 8.3, 11, 11.3, 8.2, 5, 4],
           [2.4, 4.3, 7.6, 10.9, 12.3, 11.9, 9.2, 6.2, 5]],
    "E2": [[22.6, 22.6, 26.4, 29.7, 30.4, 28.6, 23.2, 20.2, 19.5],
           [21.3, 23.3, 27.2, 29.7, 29.6, 27.7, 24.9, 21.4, 19],
           [22.6, 24.1, 27.2, 29.7, 29.6, 26.6, 23.2, 20.2, 18.1]],
}
PAPER_SWEEP = {   # panel -> curve over SWEEP_VALUES
    "G1": [10.5, 7.2, 9, 10.9, 10, 10, 10.1, 12, 12.8, 10.7, 5.7, -0.3, -9.1, -16.6, -16.6, -10],
    "G2": [-13.6, -15.4, -17.1, -17.5, -17.2, -17.2, -17.4, -16.3, -13.2, -9.9, -8.6, -7.3, -4.8, -1.5, 0.4, 0.6],
    "H1": [-7.8, 0.8, 7.7, 9, 10, 10, 13, 16, 18.9, 19, 19],
    "H2": [-9.3, -10.5, -13.1, -14.9, -14.8, -13.9, -12.8, -11.7, -11.1, -10.7, -10.4],
    "I1": [10, 10.1, 12, 14, 14, 13.9, 11, 8, 6.1, 7],
    "I2": [-10, -8.9, -7.6, -7.2, -7.8, -8.6, -10.2, -12.2, -13, -12.3],
}
# axis limits and ticks exactly as in the published figure -- do not change
AXES = {
    "C1": dict(xlim=(10, 90), ylim=(0, 15.1), xticks=[25, 50, 75], yticks=[5, 10, 15]),
    "D1": dict(xlim=(10, 90), ylim=(0, 30.1), xticks=[25, 50, 75], yticks=[10, 20, 30]),
    "E1": dict(xlim=(10, 90), ylim=(0, 15.1), xticks=[25, 50, 75], yticks=[5, 10, 15]),
    "C2": dict(xlim=(10, 90), ylim=(0, 45.2), xticks=[25, 50, 75], yticks=[20, 40]),
    "D2": dict(xlim=(10, 90), ylim=(0, 45.2), xticks=[25, 50, 75], yticks=[20, 40]),
    "E2": dict(xlim=(10, 90), ylim=(0, 45.2), xticks=[25, 50, 75], yticks=[20, 40]),
    "F1": dict(xlim=(9.4, 95.4), ylim=(3.5, 13.5), xticks=[25, 50, 75], yticks=[5, 10]),
    "F2": dict(xlim=(9.4, 95.4), ylim=(16.1, 31.5), xticks=[25, 50, 75], yticks=[20, 25, 30]),
    "G1": dict(xlim=(0, 1.5), ylim=(-18.6, 14.8), xticks=[0, 0.5, 1, 1.5], yticks=[-10, 0, 10]),
    "G2": dict(xlim=(0, 1.5), ylim=(-18.5, 0.4), xticks=[0, 0.5, 1, 1.5], yticks=[-10, 0]),
    "H1": dict(xlim=(5, 15), ylim=(-10.4, 20.6), xticks=[5, 10, 15], yticks=[0, 20]),
    "H2": dict(xlim=(5, 15), ylim=(-15.2, -8.8), xticks=[5, 10, 15], yticks=[-15, -12.5, -10]),
    "I1": dict(xlim=(0, 9), ylim=(5.6, 14.5), xticks=[0, 5], yticks=[7.5, 10, 12.5]),
    "I2": dict(xlim=(0, 9), ylim=(-13.3, -6.9), xticks=[0, 5], yticks=[-12.5, -10, -7.5]),
}


# The published Delta-A panels (G2, H2, I2) are, to within ~1-2 Hz, HALF the
# peak difference of the paper's own C-E curves at the same conductances
# (e.g. G_Kdr=10: D1/D2 peaks 6.7 and 33.8 -> -27.1; H2 shows -13.9.
#  G_h=5: 12.3 - 29.7 = -17.4 -> I2 shows -8.6).  So the published Delta-A
# axes are on half the scale of the published C-E axes.  To draw the model on
# the published axes we use the same convention.  Set DA_SCALE = 1.0 for the
# plain difference of peak rates (it will then mostly fall below the axes).
DA_SCALE = 0.5


def apply_axes(ax, panel):
    a = AXES[panel]
    ax.set_xlim(*a["xlim"]); ax.set_ylim(*a["ylim"])
    ax.set_xticks(a["xticks"]); ax.set_yticks(a["yticks"])
    ax.spines[["top", "right"]].set_visible(False)


# ----------------------------------------------------------------------------
# 2. MODEL + SIMULATOR  (vectorised over a batch of independent cells)
# ----------------------------------------------------------------------------
def _sig(V, th, s):
    return 1.0 / (1.0 + np.exp(-(V - th) / s))


def simulate(batch, record=None, **common):
    """Simulate len(batch) independent two-compartment cells in parallel.

    batch  : list of dicts, each overriding PARAMS for one cell
             (any conductance, reversal, kinetic or stimulus parameter).
    common : overrides applied to all cells (also T, dt, seed, kinetics).
    record : None or number of trailing ms of (Vs, Vd) to return.
    Returns list of somatic spike-time arrays (ms) [, t, V[time, comp, cell]].
    """
    N = len(batch)
    P = [dict(PARAMS, **common, **b) for b in batch]
    q = dict(PARAMS, **common)

    def pair(k):   # -> array (2 compartments, N cells)
        return np.array([np.broadcast_to(np.asarray(p[k], float), (2,)) for p in P]).T.copy()

    def scal(k):
        return np.array([p[k] for p in P], float)

    g = {ch: pair("g_" + ch) for ch in CHANNELS}
    E_h, th_p, s_p = scal("E_h"), scal("th_p"), scal("s_p")
    gc = np.vstack([scal("g_c"), scal("g_c") / scal("rho")])
    I_dc, w, D = pair("I_dc"), pair("stim_w"), pair("D")
    sig_ou, tau_ou = pair("sigma_ou"), scal("tau_ou")
    eta = np.zeros((2, N))                              # OU noise current
    ns = max(len(p["sines"]) for p in P)
    A, F, PH = np.zeros((ns, N)), np.zeros((ns, N)), np.zeros((ns, N))
    for j, p in enumerate(P):
        for i, s in enumerate(p["sines"]):
            A[i, j], F[i, j], PH[i, j] = s
    W = 2e-3 * np.pi * F                               # rad/ms
    dt, T = q["dt"], q["T"]
    nsteps = int(round(T / dt))
    (a0, a1), (b0, b1) = q["tau_t_a"], q["tau_t_b"]
    C, E_L, E_Na, E_K, E_Ca = q["C"], q["E_L"], q["E_Na"], q["E_K"], q["E_Ca"]
    for k, v in PARAMS.items():        # kinetic scalars may differ between cells
        if isinstance(v, float) and k not in ("T", "dt", "t_skip", "isi_burst", "v_spike", "v_rearm", "tau_ou",
                                                    "v_floor", "spike_rise", "spike_drop"):
            col = scal(k)
            q[k] = col[0] if np.all(col == col[0]) else col

    def deriv(S, t):
        V, h, n, b, z, r, c, qs, tt, Ca = S
        Ca = np.maximum(Ca, 1e-12)
        I_Ca = g["HCa"] * r * r * (V - E_Ca)
        I_ion = (g["L"] * (V - E_L)
                 + (g["NaT"] * _sig(V, q["th_m"], q["s_m"]) ** 3 * h
                    + g["NaP"] * _sig(V, th_p, s_p)) * (V - E_Na)
                 + (g["Kdr"] * n ** 4
                    + g["KA"] * _sig(V, q["th_a"], q["s_a"]) ** 3 * b
                    + g["KM"] * z
                    + g["fKCa"] * c / (1.0 + q["a_c"] / Ca)
                    + g["sKCa"] * qs) * (V - E_K)
                 + I_Ca
                 + g["h"] * tt * (V - E_h))
        I_sin = (A * np.sin(W * t + PH)).sum(0) if ns else 0.0
        out = np.empty_like(S)
        out[0] = (-I_ion + gc * (V[::-1] - V) + I_dc + w * I_sin + eta) / C
        out[1] = (_sig(V, q["th_h"], q["s_h"]) - h) / (q["tau_h0"] + q["tau_h1"] * _sig(V, q["th_ht"], q["s_ht"]))
        out[2] = (_sig(V, q["th_n"], q["s_n"]) - n) / (q["tau_n0"] + q["tau_n1"] * _sig(V, q["th_nt"], q["s_nt"]))
        out[3] = (_sig(V, q["th_b"], q["s_b"]) - b) / q["tau_b"]
        out[4] = (_sig(V, q["th_z"], q["s_z"]) - z) / q["tau_z"]
        out[5] = (_sig(V, q["th_r"], q["s_r"]) - r) / q["tau_r"]
        out[6] = (_sig(V, q["th_c"], q["s_c"]) - c) / q["tau_c"]
        out[7] = (1.0 / (1.0 + q["a_q"] ** 4 / Ca ** 4) - qs) / q["tau_q"]
        out[8] = (_sig(V, q["th_t"], q["s_t"]) - tt) / (
            1.0 / (np.exp(a0 + a1 * V) + np.exp(b0 + b1 * V)) + q["tau_t_0"])
        out[9] = -q["nu"] * I_Ca - Ca / q["tau_Ca"]
        return out

    V0 = np.full((2, N), -70.0)
    Z = np.zeros((2, N))
    S = np.array([V0, _sig(V0, q["th_h"], q["s_h"]), _sig(V0, q["th_n"], q["s_n"]),
                  _sig(V0, q["th_b"], q["s_b"]), _sig(V0, q["th_z"], q["s_z"]),
                  Z, Z, Z, _sig(V0, q["th_t"], q["s_t"]), Z + 1e-4])
    rng = np.random.default_rng(q["seed"])
    noise = np.sqrt(2.0 * D * dt)
    noisy = bool(noise.any())
    ou = bool(sig_ou.any())
    armed = np.ones(N, bool)
    prom = q["spike_mode"] == "prominence"
    trough = np.full(N, np.inf); peak = np.full(N, -np.inf)
    spikes = [[] for _ in range(N)]
    nrec = int(round(record / dt)) if record else 0
    rec = np.empty((nrec, 2, N), np.float32) if nrec else None
    for i in range(nsteps):
        t = i * dt
        k1 = deriv(S, t)
        k2 = deriv(S + 0.5 * dt * k1, t + 0.5 * dt)
        k3 = deriv(S + 0.5 * dt * k2, t + 0.5 * dt)
        k4 = deriv(S + dt * k3, t + dt)
        S = S + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        if noisy:
            S[0] += noise * rng.standard_normal((2, N))
        if ou:
            eta += -eta * dt / tau_ou + sig_ou * np.sqrt(2 * dt / tau_ou) * rng.standard_normal((2, N))
        vs = S[0, 0]
        if prom:
            trough = np.where(armed, np.minimum(trough, vs), trough)
            up = armed & (vs > q["v_floor"]) & (vs - trough > q["spike_rise"])
        else:
            up = armed & (vs > q["v_spike"])
        if up.any():
            for j in np.flatnonzero(up):
                spikes[j].append(t + dt)
            armed[up] = False
            peak[up] = vs[up]
        if prom:
            peak = np.where(armed, peak, np.maximum(peak, vs))
            re = ~armed & (vs < peak - q["spike_drop"])
            armed |= re
            trough = np.where(re, vs, trough)
        else:
            armed |= vs < q["v_rearm"]
        if nrec and i >= nsteps - nrec:
            rec[i - (nsteps - nrec)] = S[0]
    spikes = [np.asarray(s) for s in spikes]
    if nrec:
        return spikes, (np.arange(nsteps - nrec, nsteps) + 1) * dt, rec
    return spikes


# ----------------------------------------------------------------------------
# 3. SPIKE ANALYSIS
# ----------------------------------------------------------------------------
def classify(sp, isi_burst=PARAMS["isi_burst"]):
    """Split spike times into single spikes (SS) and burst onsets (BS).
    A burst = >= 2 spikes with ISI < isi_burst; only its first spike counts."""
    sp = np.asarray(sp, float)
    if sp.size < 2:
        return sp, np.array([])
    short = np.diff(sp) < isi_burst
    prev, nxt = np.r_[False, short], np.r_[short, False]
    return sp[~(prev | nxt)], sp[nxt & ~prev]


def rates(sp, t0, t1):
    ss, bs = classify(sp[(sp >= t0) & (sp < t1)])
    return 1e3 * len(ss) / (t1 - t0), 1e3 * len(bs) / (t1 - t0)


def pls(phases):
    """Bias-corrected phase-locking statistic, PLS = (PLV^2 N - 1)/(N - 1)."""
    n = len(phases)
    if n < 2:
        return np.nan
    plv = np.abs(np.exp(1j * np.asarray(phases)).mean())
    return (plv ** 2 * n - 1.0) / (n - 1.0)


def peak(freqs, y):
    """Resonance frequency and amplitude of a rate-vs-frequency curve.
    The curve is 3-point smoothed; the peak is the highest interior local
    maximum (a resonance is a peak inside the scanned band, not a curve that
    is simply highest at the lowest or highest frequency), refined by
    parabolic interpolation.  Falls back to the global maximum if the curve
    is monotonic."""
    ys = np.convolve(np.r_[y[0], y, y[-1]], [0.25, 0.5, 0.25], mode="valid")
    inner = [k for k in range(1, len(ys) - 1) if ys[k] >= ys[k - 1] and ys[k] >= ys[k + 1]]
    if not inner:
        k = int(np.argmax(ys))
        return freqs[k], ys[k]
    k = max(inner, key=lambda i: ys[i])
    a, b, c = ys[k - 1], ys[k], ys[k + 1]
    den = a - 2 * b + c
    off = 0.5 * (a - c) / den if den < 0 else 0.0
    return freqs[k] + off * (freqs[1] - freqs[0]), b - 0.25 * (a - c) * off


def resonance_curves(conditions, freqs, trials, amp=None, **common):
    """SS and BS firing rate vs input frequency for a list of parameter dicts.
    Returns two arrays [condition, frequency] (mean over trials)."""
    amp = FIG3_AMP if amp is None else amp
    batch = [dict(c, sines=((amp, f, 0.0),))
             for c in conditions for f in freqs for _ in range(trials)]
    q = dict(PARAMS, **common)
    sp = simulate(batch, **common)
    r = np.array([rates(s, q["t_skip"], q["T"]) for s in sp])
    r = r.reshape(len(conditions), len(freqs), trials, 2).mean(2)
    return r[..., 0], r[..., 1]


# ----------------------------------------------------------------------------
# 4. FIGURE 3 : interleaved single / burst firing-rate resonance
# ----------------------------------------------------------------------------
def _schematic(ax, theta_gamma=False):
    import matplotlib.patches as mp
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off"); ax.set_aspect("equal")
    ax.add_patch(mp.Rectangle((5.6, 5.0), 0.8, 4.2, fc="#6fcbdc", ec="k", lw=2))
    ax.add_patch(mp.Circle((6.0, 3.6), 1.6, fc="#6fcbdc", ec="k", lw=2))
    x = np.linspace(0.3, 3.3, 300)
    if theta_gamma:
        ax.plot(x, 5.6 + 0.9 * np.sin(2 * np.pi * (x - 0.3) / 0.75), color="crimson", lw=1.6)
        ax.plot(x, 3.2 + 0.5 * np.sin(2 * np.pi * (x - 0.3) / 0.25), color="crimson", lw=1)
        ax.text(0.0, 7.0, "theta", fontsize=8); ax.text(0.0, 1.9, "gamma", fontsize=8)
    else:
        ax.plot(x, 4.2 + 1.2 * np.sin(2 * np.pi * (x - 0.3) / 0.6), color="crimson", lw=1.4)
    ax.annotate("", xy=(4.3, 3.9), xytext=(3.5, 3.9), arrowprops=dict(arrowstyle="-|>", color="k"))
    ax.text(4.3, 8.8, "dend:  $G_h$", fontsize=8, ha="right")
    ax.text(7.9, 1.0, "soma:\n$G_{NaT}$ $G_{NaP}$\n$G_{Kdr}$ $G_{KA}$ $G_{KM}$\n"
                      "$G_{HCa}$ $G_{fKCa}$ $G_{sKCa}$", fontsize=7, va="bottom")


def _clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def figure3(trials=8, sweep_trials=4, quick=False, overlay=True,
            out="fig3_two_compartment", **common):
    """Fig 3.  Model = solid lines.  With overlay=True the curves digitised
    from the published figure are drawn dashed in the same colour, on the
    published axis ranges (AXES), so the fit can be read off directly."""
    import matplotlib.pyplot as plt
    common = dict(FIG3, **common)
    sweeps = {k: (v[::3] if quick else v) for k, v in SWEEP_VALUES.items()}
    if quick:
        trials, sweep_trials = 2, 1

    # --- panels C-E: the paper's 10 Hz grid --------------------------------
    pconds = [set_g(ch, v) for ch in ["NaP", "Kdr", "h"] for v in PANEL_VALUES[ch]]
    print(f"[Fig 3] C-E: {len(pconds)} conditions x {len(PAPER_FREQS)} frequencies x {trials} trials")
    SSp, BSp = resonance_curves(pconds, PAPER_FREQS, trials, **common)
    # --- panels F-I: 5 Hz grid (as in the paper's panel F) -----------------
    sconds, index = [{}], {}
    for ch in sweeps:
        for v in sweeps[ch]:
            index[(ch, v)] = len(sconds); sconds.append(set_g(ch, v))
    print(f"[Fig 3] F-I: {len(sconds)} conditions x {len(FIG3_FREQS)} frequencies x {sweep_trials} trials")
    SSs, BSs = resonance_curves(sconds, FIG3_FREQS, sweep_trials, **dict(common, seed=PARAMS["seed"] + 1))
    # --- panel B: example trace, default parameters, 40 Hz -----------------
    _, tr, vr = simulate([dict(sines=((FIG3_AMP, 40.0, 0.0),))], record=200.0,
                         **dict(common, T=1500.0, seed=3))

    fig = plt.figure(figsize=(11, 13.5))
    gs = fig.add_gridspec(5, 6, height_ratios=[0.8, 1, 1, 1, 1], hspace=0.8, wspace=1.2)
    _schematic(fig.add_subplot(gs[0, 0:2]))
    ax = fig.add_subplot(gs[0, 2:6])
    ax.plot(tr - tr[0], vr[:, 0, 0], "k", lw=0.9)
    ax.set_xlabel("Time (ms)"); ax.set_ylabel("Vs (mV)"); _clean(ax)
    ax.set_title("B   default parameters, 40 Hz input", loc="left", fontsize=10)

    colors = ["tab:blue", "tab:orange", "tab:green"]
    err = {}
    for col, ch in enumerate(["NaP", "Kdr", "h"]):
        for row, (R, name) in enumerate([(SSp, "SS"), (BSp, "BS")]):
            panel = "CDE"[col] + str(row + 1)
            ax = fig.add_subplot(gs[1 + row, 2 * col:2 * col + 2])
            for k, (v, c) in enumerate(zip(PANEL_VALUES[ch], colors)):
                y = R[3 * col + k]
                ax.plot(PAPER_FREQS, y, color=c, lw=2.2, label=f"{LABEL[ch]} = {v:g}")
                if overlay:
                    ax.plot(PAPER_FREQS, PAPER[panel][k], color=c, lw=1.5, ls="--", alpha=0.75)
            err[panel] = float(np.sqrt(np.nanmean((R[3 * col:3 * col + 3] - np.array(PAPER[panel])) ** 2)))
            ax.set_ylabel(f"{name} (Hz)"); apply_axes(ax, panel)
            ax.set_title(panel + (f"     rms error {err[panel]:.1f} Hz" if overlay else ""),
                         loc="left", fontsize=10)
            if row == 0:
                ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0.25, 1.12))
            else:
                ax.set_xlabel("Freq (Hz)")

    # panel F: how df and dA are measured (default parameters)
    for row, (R, name) in enumerate([(SSs, "SS"), (BSs, "BS")]):
        ax = fig.add_subplot(gs[3 + row, 0:2])
        fpk, apk = peak(FIG3_FREQS, R[0])
        ax.plot(FIG3_FREQS, R[0], "k", lw=1.5); ax.plot(fpk, apk, "o", color="red", ms=9, clip_on=False)
        ax.axvline(fpk, color="red", ls=":", lw=1)
        ax.set_ylabel(f"{name}\nFiring rate (Hz)"); apply_axes(ax, f"F{row + 1}")
        if row == 0:
            ax.set_title(r"F   $\Delta f=f_{SS}-f_{BS}$,  $\Delta A=A_{SS}-A_{BS}$", loc="left", fontsize=10)
        else:
            ax.set_xlabel("Freq (Hz)")

    # panels G-I: df and dA versus conductance
    sub = gs[3:5, 2:6].subgridspec(3, 2, hspace=1.0, wspace=0.5)
    for row, ch in enumerate(["NaP", "Kdr", "h"]):
        idx = [index[(ch, v)] for v in sweeps[ch]]
        pk_ss = np.array([peak(FIG3_FREQS, SSs[i]) for i in idx])
        pk_bs = np.array([peak(FIG3_FREQS, BSs[i]) for i in idx])
        df, dA = pk_ss[:, 0] - pk_bs[:, 0], DA_SCALE * (pk_ss[:, 1] - pk_bs[:, 1])
        print(f"   {ch:>3}: values {np.round(sweeps[ch], 2).tolist()}\n        df {np.round(df, 0).tolist()}"
              f"\n        dA {np.round(dA, 0).tolist()}")
        da_lab = r"$\Delta$A (Hz)" if DA_SCALE == 1 else rf"$\Delta$A $\times${DA_SCALE:g} (Hz)"
        for k, (y, lab) in enumerate([(df, r"$\Delta$f (Hz)"), (dA, da_lab)]):
            panel = "GHI"[row] + str(k + 1)
            ax = fig.add_subplot(sub[row, k])
            ax.plot(sweeps[ch], y, "k", lw=2.2)
            if overlay:
                ax.plot(SWEEP_VALUES[ch], PAPER_SWEEP[panel], color="0.45", lw=1.5, ls="--")
            ax.axhline(0, color="red", ls="--", lw=1)
            ax.set_xlabel(LABEL[ch]); ax.set_ylabel(lab); apply_axes(ax, panel)
            ax.set_title(panel, loc="left", fontsize=10)
            lo, hi = AXES[panel]["ylim"]
            if np.mean((y < lo) | (y > hi)) > 0.5:      # axes stay as published
                ax.text(0.98, 0.06, f"model off scale: {y.min():.0f} to {y.max():.0f} Hz",
                        transform=ax.transAxes, ha="right", fontsize=7, color="k")
    fig.suptitle("Fig 3 - two-compartment CA1 model"
                 + ("   (solid: model,  dashed: published figure)" if overlay else ""), y=0.995, fontsize=12)
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=150, bbox_inches="tight")
    if overlay:
        print("   rms error vs paper (Hz): " + "  ".join(f"{k} {v:.1f}" for k, v in err.items()))
    print(f"[Fig 3] saved {out}.png / .pdf")
    return dict(SS=SSp, BS=BSp, SS_sweep=SSs, BS_sweep=BSs, index=index, rms=err)


# ----------------------------------------------------------------------------
# 5. FIGURE 4 : phase locking of SS and BS to simultaneous theta and gamma
# ----------------------------------------------------------------------------
def figure4(trials=10, quick=False, out="fig4_two_compartment", **common):
    import matplotlib.pyplot as plt
    from scipy.stats import ttest_ind
    common = dict(FIG4, **common)
    q = dict(PARAMS, **common)
    if quick:
        trials = 4
    (_, f_th, ph_th), (_, f_ga, ph_ga) = q["sines"]
    keys = [(ch, v) for ch in ["NaP", "Kdr", "h"] for v in PANEL_VALUES[ch]]
    batch = [set_g(ch, v) for ch, v in keys for _ in range(trials)]
    print(f"[Fig 4] {len(keys)} conditions x {trials} trials = {len(batch)} cells")
    sp = simulate(batch, **common)

    def phase(t, f, ph):     # phase of the (pure sinusoidal) input at the spike
        return 2e-3 * np.pi * f * t + ph

    res = {}                 # (ch, v) -> array [trial, (thBS, thSS, gaBS, gaSS)]
    for i, key in enumerate(keys):
        rows = []
        for s in sp[i * trials:(i + 1) * trials]:
            ss, bs = classify(s[s >= q["t_skip"]])
            rows.append([pls(phase(x, f, ph)) if len(x) >= 5 else np.nan
                         for f, ph in ((f_th, ph_th), (f_ga, ph_ga)) for x in (bs, ss)])
        res[key] = np.array(rows)

    # example traces (panel B): G_Kdr = 5 and 10
    _, tr, vr = simulate([set_g("Kdr", 5.0), set_g("Kdr", 10.0)], record=1000.0,
                         **dict(common, T=1500.0, seed=3))

    fig = plt.figure(figsize=(10, 13))
    gs = fig.add_gridspec(6, 3, height_ratios=[0.9, 0.9, 0.9, 1, 1, 1], hspace=0.75, wspace=0.3)
    _schematic(fig.add_subplot(gs[0, 0]), theta_gamma=True)
    for k, v in enumerate([5, 10]):
        ax = fig.add_subplot(gs[1 + k, :])
        ax.plot(tr, vr[:, 0, k], "k", lw=0.7); ax.set_ylabel("Vs (mV)"); _clean(ax)
        ax.set_title(("B   " if k == 0 else "     ") + f"$G_{{Kdr}}$ = {v}", loc="left", fontsize=10)
    ax.set_xlabel("Time (ms)")
    bar_c = ["#ee2024", "#3953a4", "#faa51a", "#6fcbdc"]
    with np.errstate(all="ignore"):
        for col, ch in enumerate(["NaP", "Kdr", "h"]):
            for row, v in enumerate(PANEL_VALUES[ch]):
                ax = fig.add_subplot(gs[3 + row, col])
                r = res[(ch, v)]
                n = np.sum(~np.isnan(r), 0)
                m = np.where(n > 0, np.nanmean(np.where(n > 0, r, 0), 0), 0.0)
                sem = np.where(n > 1, np.nanstd(np.where(n > 0, r, 0), 0, ddof=1) / np.sqrt(np.maximum(n, 1)), 0.0)
                ax.bar(range(4), m, yerr=sem, color=bar_c, edgecolor="k")
                for a, b in ((0, 1), (2, 3)):       # BS vs SS within a band
                    x, y = r[:, a][~np.isnan(r[:, a])], r[:, b][~np.isnan(r[:, b])]
                    if len(x) > 2 and len(y) > 2:
                        p = ttest_ind(x, y, equal_var=False).pvalue
                        d = (x.mean() - y.mean()) / np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
                        print(f"   {ch:>3} = {v:<4g} {'theta' if a == 0 else 'gamma'}: "
                              f"PLS BS {x.mean():.2f}  SS {y.mean():.2f}  p = {p:.3g}  d = {d:+.2f}")
                        if p < 0.05:
                            top = min(max(m[a], m[b]) + 0.12, 0.97)
                            ax.plot([a, b], [top, top], "k", lw=1.5, clip_on=False)
                            ax.text((a + b) / 2, top, "*", ha="center", fontsize=12, clip_on=False)
                ax.set_ylim(0, 1.0); ax.set_yticks([0, 0.5, 1]); ax.set_xticks(range(4))
                ax.set_xticklabels(["BS", "SS", "BS", "SS"] if row == 2 else [])
                if row == 2:
                    ax.set_xlabel("Theta            Gamma")
                if col == 0:
                    ax.set_ylabel("PLS")
                ax.set_title(f"{'CDE'[col]}{row + 1}   {LABEL[ch]} = {v:g}", loc="left", fontsize=10)
                _clean(ax)
    fig.suptitle("Fig 4 protocol - two-compartment CA1 model", y=0.995, fontsize=12)
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=150, bbox_inches="tight")
    print(f"[Fig 4] saved {out}.png / .pdf")
    return res


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fig", default="3", choices=["3", "4", "both"])
    ap.add_argument("--quick", action="store_true", help="coarse grid / few trials")
    ap.add_argument("--trials", type=int, default=None)
    ap.add_argument("--show", action="store_true", help="open the figure windows")
    ap.add_argument("--cell", default="rates", choices=["rates", "trace"],
                    help="rates: fitted to Fig 3 C-E rate curves; trace: fitted to the Fig 3B/4B voltage traces")
    ap.add_argument("--no-overlay", action="store_true",
                    help="Fig 3: do not draw the published curves (dashed)")
    args = ap.parse_args()
    if not args.show:
        import matplotlib
        matplotlib.use("Agg")
    kw = {} if args.trials is None else {"trials": args.trials}
    use_cell(args.cell)
    sfx = "" if args.cell == "rates" else "_tracecell"
    t0 = time.time()
    if args.fig in ("3", "both"):
        figure3(quick=args.quick, overlay=not args.no_overlay, out="fig3_two_compartment" + sfx, **kw)
    if args.fig in ("4", "both"):
        figure4(quick=args.quick, out="fig4_two_compartment" + sfx, **kw)
    print(f"done in {time.time() - t0:.0f} s")
    if args.show:
        import matplotlib.pyplot as plt
        plt.show()
