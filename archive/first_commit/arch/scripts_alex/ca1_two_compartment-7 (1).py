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
#               [fig] paper figure captions      [fit] not given in the paper
#                                                      -> chosen here
PARAMS = dict(
    # passive
    C=1.0,                    # uF/cm2                                    [T1]
    E_L=-70.0, E_Na=55.0, E_K=-90.0, E_Ca=120.0,   # mV                   [T1]
    E_h=-30.0,                # mV. Table 1 prints I_h with (V - V_K); a
                              # hyperpolarisation-activated current with
                              # E = -90 mV silences the cell, so the standard
                              # mixed-cation reversal is used.            [fit]
    # maximal conductances, mS/cm2 : (soma, dendrite)
    g_L=(0.04, 0.04),         #                                           [T1]
    g_NaT=(35.0, 0.0),        #                                           [T1]
    g_NaP=(0.93, 0.0),        #                                           [fig]
    g_Kdr=(5.86, 0.0),        #                                           [fig]
    g_KA=(2.8, 0.0),          #                                           [T1]
    g_KM=(2.4, 0.0),          #                                           [T1]
    g_HCa=(0.17, 0.0),        #                                           [T1]
    g_fKCa=(9.05, 0.0),       #                                           [T1]
    g_sKCa=(2.8, 0.0),        #                                           [T1]
    g_h=(0.0, 8.46),          # dendritic I_h                             [fig]
    # coupling
    g_c=0.2,                  # axial conductance, mS/cm2 (0 -> 1 compartment) [T1]
    rho=1.0,                  # dendrite/soma area ratio (paper: symmetric)  [fit]
    # gating: half-activation theta (mV), slope sigma (mV), time constants (ms)
    th_m=-30.0, s_m=9.5,                                   # NaT act.      [T1]
    th_h=-45.0, s_h=-7.0, th_ht=-40.5, s_ht=-6.0,          # NaT inact.    [T1][code]
    th_p=-38.0, s_p=3.0,      # NaP. Table 1: -35 mV, code: -47 mV; -38 mV
                              # puts the burst->single switch near
                              # g_NaP ~ 1.1 as in Fig 3G.                  [fit]
    th_n=-35.0, s_n=10.0, th_nt=-27.0, s_nt=-15.0,         # Kdr           [T1][code]
    th_a=-50.0, s_a=20.0,                                  # KA act.       [T1]
    th_b=-80.0, s_b=-6.0, tau_b=15.0,                      # KA inact.     [T1]
    th_z=-39.0, s_z=5.0, tau_z=75.0,                       # KM            [T1]
    th_r=-20.0, s_r=10.0, tau_r=1.0,                       # HCa           [code]
    th_c=-30.0, s_c=7.0, tau_c=2.0, a_c=6.0,               # fKCa          [code]
    a_q=2.0, tau_q=450.0,                                  # sKCa          [T1]
    nu=0.13, tau_Ca=13.0,                                  # Ca pool       [T1]
    th_t=-84.0, s_t=-10.2,    # I_h (opens with hyperpolarisation)         [T1]
    tau_t_a=(-17.9, 0.116),   # tau_t = 1/(exp(a0+a1 V)+exp(b0+b1 V)) + tau0 [T1]
    tau_t_b=(-1.84, 0.09),
    tau_t_0=0.1,
    # stimulus
    I_dc=(6.0, 0.0),          # constant current, uA/cm2                   [fit]
    sines=((4.0, 40.0, 0.0),),  # sinusoids: (amplitude uA/cm2, freq Hz, phase rad)
    stim_w=(1.0, 0.0),        # share of the sinusoid into (soma, dendrite)
    D=(15.0, 15.0),           # white-noise intensity, dV += sqrt(2 D dt) xi [fit]
    # numerics
    T=4500.0,                 # ms simulated
    t_skip=500.0,             # ms discarded -> 4 s analysed, as in the paper
    dt=0.05,                  # ms, RK4 (+ Euler-Maruyama noise, as authors' code)
    seed=1,
    # spike analysis
    isi_burst=14.0,           # ms: ISI < 14 ms -> burst                   [T1]
    v_spike=-10.0,            # mV: upward crossing = spike
    v_rearm=-30.0,            # mV: must fall below before the next spike
)

# ---- the two figures are nothing but re-parametrisations of PARAMS ----------
FIG3 = dict(I_dc=(6.0, 0.0))                 # + one sinusoid, 10..90 Hz, amp 4
FIG3_AMP = 4.0
FIG3_FREQS = np.arange(10.0, 91.0, 5.0)
FIG4 = dict(I_dc=(0.0, 0.0),                 # theta + gamma together
            sines=((6.0, 10.0, 0.0), (3.0, 40.0, 0.0)))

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
# 2. MODEL + SIMULATOR  (vectorised over a batch of independent cells)
# ----------------------------------------------------------------------------
def _sig(V, th, s):
    return 1.0 / (1.0 + np.exp(-(V - th) / s))


def simulate(batch, record=None, **common):
    """Simulate len(batch) independent two-compartment cells in parallel.

    batch  : list of dicts, each overriding PARAMS for one cell
             (conductances, E_h, g_c, rho, th_p, I_dc, sines, stim_w, D).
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
    E_h, th_p = scal("E_h"), scal("th_p")
    gc = np.vstack([scal("g_c"), scal("g_c") / scal("rho")])
    I_dc, w, D = pair("I_dc"), pair("stim_w"), pair("D")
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

    def deriv(S, t):
        V, h, n, b, z, r, c, qs, tt, Ca = S
        Ca = np.maximum(Ca, 1e-12)
        I_Ca = g["HCa"] * r * r * (V - E_Ca)
        I_ion = (g["L"] * (V - E_L)
                 + (g["NaT"] * _sig(V, q["th_m"], q["s_m"]) ** 3 * h
                    + g["NaP"] * _sig(V, th_p, q["s_p"])) * (V - E_Na)
                 + (g["Kdr"] * n ** 4
                    + g["KA"] * _sig(V, q["th_a"], q["s_a"]) ** 3 * b
                    + g["KM"] * z
                    + g["fKCa"] * c / (1.0 + q["a_c"] / Ca)
                    + g["sKCa"] * qs) * (V - E_K)
                 + I_Ca
                 + g["h"] * tt * (V - E_h))
        I_sin = (A * np.sin(W * t + PH)).sum(0) if ns else 0.0
        out = np.empty_like(S)
        out[0] = (-I_ion + gc * (V[::-1] - V) + I_dc + w * I_sin) / C
        out[1] = (_sig(V, q["th_h"], q["s_h"]) - h) / (0.1 + 0.75 * _sig(V, q["th_ht"], q["s_ht"]))
        out[2] = (_sig(V, q["th_n"], q["s_n"]) - n) / (0.1 + 0.5 * _sig(V, q["th_nt"], q["s_nt"]))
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
    armed = np.ones(N, bool)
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
        vs = S[0, 0]
        up = armed & (vs > q["v_spike"])
        if up.any():
            for j in np.flatnonzero(up):
                spikes[j].append(t + dt)
            armed[up] = False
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


def resonance_curves(conditions, freqs, trials, amp=FIG3_AMP, **common):
    """SS and BS firing rate vs input frequency for a list of parameter dicts.
    Returns two arrays [condition, frequency] (mean over trials)."""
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


def figure3(trials=3, quick=False, out="fig3_two_compartment", **common):
    import matplotlib.pyplot as plt
    common = dict(FIG3, **common)
    freqs = np.arange(10.0, 91.0, 10.0) if quick else FIG3_FREQS
    sweeps = {k: (v[::3] if quick else v) for k, v in SWEEP_VALUES.items()}
    if quick:
        trials = 1
    conds, index = [{}], {"default": 0}
    for ch in PANEL_VALUES:
        for v in list(PANEL_VALUES[ch]) + list(sweeps[ch]):
            if (ch, v) not in index:
                index[(ch, v)] = len(conds)
                conds.append(set_g(ch, v))
    print(f"[Fig 3] {len(conds)} conditions x {len(freqs)} frequencies x {trials} trials "
          f"= {len(conds) * len(freqs) * trials} cells")
    SS, BS = resonance_curves(conds, freqs, trials, **common)

    # example trace (panel B): default parameters, 40 Hz
    _, tr, vr = simulate([dict(sines=((FIG3_AMP, 40.0, 0.0),))], record=400.0,
                         **dict(common, T=1500.0, seed=3))

    fig = plt.figure(figsize=(11, 13))
    gs = fig.add_gridspec(5, 6, height_ratios=[0.9, 1, 1, 1, 1], hspace=0.75, wspace=1.0)
    _schematic(fig.add_subplot(gs[0, 0:2]))
    ax = fig.add_subplot(gs[0, 2:6])
    ax.plot(tr, vr[:, 0, 0], "k", lw=0.8, label="soma")
    ax.plot(tr, vr[:, 1, 0], color="0.6", lw=0.8, label="dendrite")
    ax.set_xlabel("Time (ms)"); ax.set_ylabel("V (mV)"); ax.legend(frameon=False, ncol=2, fontsize=8,
                                                              loc="lower right", bbox_to_anchor=(1, 1))
    ax.set_title("B   default parameters, 40 Hz input", loc="left", fontsize=10); _clean(ax)

    colors = ["tab:blue", "tab:orange", "tab:green"]
    for col, ch in enumerate(["NaP", "Kdr", "h"]):
        for row, (R, name) in enumerate([(SS, "SS"), (BS, "BS")]):
            ax = fig.add_subplot(gs[1 + row, 2 * col:2 * col + 2])
            for v, c in zip(PANEL_VALUES[ch], colors):
                ax.plot(freqs, R[index[(ch, v)]], color=c, lw=2, label=f"{LABEL[ch]} = {v:g}")
            ax.set_ylabel(f"{name} (Hz)"); ax.set_ylim(bottom=0); _clean(ax)
            ax.set_title("CDE"[col] + str(row + 1), loc="left", fontsize=11)
            if row == 0:
                ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0.3, 0.95))
            else:
                ax.set_xlabel("Freq (Hz)")

    # panel F: how df and dA are measured (default parameters)
    for row, (R, name) in enumerate([(SS, "SS"), (BS, "BS")]):
        ax = fig.add_subplot(gs[3 + row, 0:2])
        y = R[0]; k = int(np.argmax(y))
        ax.plot(freqs, y, "k", lw=1.5); ax.plot(freqs[k], y[k], "o", color="red", ms=9)
        ax.axvline(freqs[k], color="red", ls=":", lw=1)
        ax.set_ylabel(f"{name} rate (Hz)"); _clean(ax)
        if row == 0:
            ax.set_title(r"F   $\Delta f=f_{SS}-f_{BS}$,  $\Delta A=A_{SS}-A_{BS}$", loc="left", fontsize=10)
        else:
            ax.set_xlabel("Freq (Hz)")

    # panels G-I: df and dA versus conductance
    sub = gs[3:5, 2:6].subgridspec(3, 2, hspace=0.9, wspace=0.45)
    for row, ch in enumerate(["NaP", "Kdr", "h"]):
        idx = [index[(ch, v)] for v in sweeps[ch]]
        df = freqs[SS[idx].argmax(1)] - freqs[BS[idx].argmax(1)]
        dA = SS[idx].max(1) - BS[idx].max(1)
        for k, (y, lab) in enumerate([(df, r"$\Delta f$ (Hz)"), (dA, r"$\Delta A$ (Hz)")]):
            ax = fig.add_subplot(sub[row, k])
            ax.plot(sweeps[ch], y, "k", lw=2); ax.axhline(0, color="red", ls="--", lw=1)
            ax.set_xlabel(LABEL[ch]); ax.set_ylabel(lab); _clean(ax)
            ax.set_title("GHI"[row] + str(k + 1), loc="left", fontsize=11)
    fig.suptitle("Fig 3 protocol - two-compartment CA1 model", y=0.995, fontsize=12)
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=150, bbox_inches="tight")
    print(f"[Fig 3] saved {out}.png / .pdf")
    return dict(freqs=freqs, SS=SS, BS=BS, index=index)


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
                            top = max(m[a], m[b]) + 0.12
                            ax.plot([a, b], [top, top], "k", lw=1.5)
                            ax.text((a + b) / 2, top, "*", ha="center", fontsize=12)
                ax.set_ylim(0, 1.15); ax.set_xticks(range(4))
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
    args = ap.parse_args()
    if not args.show:
        import matplotlib
        matplotlib.use("Agg")
    kw = {} if args.trials is None else {"trials": args.trials}
    t0 = time.time()
    if args.fig in ("3", "both"):
        figure3(quick=args.quick, **kw)
    if args.fig in ("4", "both"):
        figure4(quick=args.quick, **kw)
    print(f"done in {time.time() - t0:.0f} s")
    if args.show:
        import matplotlib.pyplot as plt
        plt.show()
