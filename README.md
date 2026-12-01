# Ceballos et al. (2025) replication: interleaved single-spike and burst resonance in CA1

Replication of Figures 1–5 of Ceballos, Chadly, Lowet and Pena (2025), *Interleaved single and bursting spiking resonance in neurons*, PLOS Computational Biology ([doi:10.1371/journal.pcbi.1013126](https://doi.org/10.1371/journal.pcbi.1013126)), and the notebooks that led up to it, October–November 2026.

- **Figs 1, 2, 5** use the authors' one-compartment `HHca` (Golomb et al. 2006 CA1 cell) from their public notebook.
- **Figs 3, 4** use the two-compartment `HHca2` (soma + dendrite with leak and I_h) from `Golomb_fitted.ipynb`, with its fitted `posterior_sample`.
- `replication-figures/` holds one standalone notebook per figure: numpy, scipy and matplotlib only, no data files, runs in an empty folder or on Colab. Their simulation results are bit-identical to `progression/07`.
- `progression/` is the record of how I got there, in date order, with the saved outputs of each notebook.

| Fig 1 · SS to BS under step input | Fig 2 · Firing-rate resonance |
|---|---|
| ![Fig 1](replication-figures/png/fig1/fig1_full.png) | ![Fig 2](replication-figures/png/fig2/fig2_full.png) |
| **Fig 3 · Interleaved SS and BS resonance** | **Fig 4 · Phase locking to θ and γ** |
| ![Fig 3](replication-figures/png/fig3/fig3_full.png) | ![Fig 4](replication-figures/png/fig4/fig4_full.png) |
| **Fig 5 · Conductances set SS and BS rates** | |
| ![Fig 5](replication-figures/png/fig5/fig5_full.png) | |

Colour in every replication figure: purple = G_NaP, orange = G_Kdr, pink = G_h, rose = soma (and the other somatic channels in Fig 5), blue = dendrite; darker = larger conductance; everything else is neutral ink.

## Repository layout

| Folder | Contents |
|---|---|
| `replication-figures/` | `fig1_…` to `fig5_…` notebooks (executed, with outputs) and `png/figN/` with one PNG per paper panel plus `figN_full.png` |
| `progression/` | Notebooks 01–08: my work in date order, cells copied verbatim from the original notebooks with their saved outputs |
| `reference/` | The three reference notebooks: the authors' code (`authors_code_Ceballos2025`), `Lowet2023_HHca2`, `Golomb_fitted` |
| `data/` | Files read by 01: the 40,000-condition θ/γ sweep (`CA1_theta_gamma_results.h5`), the combined θ + γ results, their configs, and `CA1_HHca_Reproduction_Complete.ipynb` |
| `archive/` | Original notebooks before merging (`originals/`), earlier per-figure notebooks, outputs, and the earlier repo version from Nov 20 (`repo_2026-11-20/`) |

## Phases and timeline

| Phase | Dates | Notebook | Source notebooks | What it established |
|---|---|---|---|---|
| 1 · Single-compartment and reduced models | Oct 11–23 | link only | [CA1_HHca_Reproduction_V3](https://colab.research.google.com/drive/1ToqPD04GFR-whavkWViNLoNCWmxtbd_y) | Earlier one-compartment HHca reproduction (not in this repo) |
| 1 | Oct 12 | `01_one-compartment-theta-gamma-pilot` | [CA1_Combined_Theta_Gamma](https://colab.research.google.com/drive/14gfbEWHQhRrrohLVuHrRMQR8naUMVJ6T) | One-compartment HHca under 8 Hz θ, 40 Hz γ and both; single-frequency runs match the 40,000-condition sweep spike for spike |
| 1 | Oct 23 – Nov 6 | `02_lif-axial-coupling-and-dendritic-filtering` | CA1_LIF, CA1_V1_2comp_LIF_clean, CA1_V1_2comp_LIF_v2_clean, [CA1_LIF_Axial_Coupling_EPSP](https://colab.research.google.com/drive/1i-dMueRdQ8LVKUpyieGVlIRmE3miPP7o), CA1_Reduced_Hines_Learning_Notebook | LIF and reduced models: how axial coupling, dendritic filtering and I_h shape dendrite-to-soma transfer |
| 1 | Oct 26 | link only | [CA1_LIF_EPSP_Ih_Comparison](https://colab.research.google.com/drive/1dGIWGz57cktyGcuJW_I8rAFFhjN_Jo5y) | EPSP comparison with and without I_h (not in this repo) |
| 2 · Two-compartment HHca build | Nov 15–16 | `03_baselines-and-two-compartment-build` | [replication2025-V1](https://colab.research.google.com/drive/1pIGMGlWWYXYPUShO1b0eU8j_1-tnuG7B), [replication2025_V2](https://colab.research.google.com/drive/1g6q-dOW_10-W-rPQE-YFjy0HTvmsfurJ) | One-compartment baselines; first two-compartment model; E_h as printed in Table 1 (−90 mV) against −30 mV |
| 3 · Replication attempts before the authors' code | Nov 16–18 | `04_one-compartment-step-and-sine-input` | [One-compart](https://colab.research.google.com/drive/1X1NtOkwDFFdZzj9f53Rw7e3Tms7f-PoS) | Step and 10 / 40 Hz sine traces while varying G_NaP and G_Kdr |
| 2, Rebuild section 3 | ≥ Nov 16; Rebuild Nov 18 | `05_two-compartment-matched-sweeps` | CA1_TwoComp_Matched_Sweeps, CA1_TwoComp_Ceballos2025_Rebuild (Colab links not recorded) | Input at soma, dendrite or both under constant, θ, γ and θ + γ drive; Table 1 conductances give 0 spikes |
| 3 | Nov 20 | link only | [Fig3_night_s2b](https://colab.research.google.com/drive/1l97rhVvM6Xglz_hVVDEK_vsesR9jWU2_) | Fig 3 attempt (not in this repo) |
| 4 · Replication with Golomb_fitted | Nov 21 | `06_figs1-5-first-pass` | Ceballos2025_Figs1-5 (Colab link not recorded) | Figs 1–5 reproduced with the authors' HHca and the fitted HHca2 |
| 4 | Nov 21–30 | `07_figs1-5-organized` | [Ceballos2025_Figs1-5_organized](https://colab.research.google.com/drive/1bi5faixC0zhdSZrP-m0fdeOQy-MRCzUg) | Same simulations and data as 06, reorganized per figure; source for `replication-figures/` |
| 5 · My own tests | Nov 21–30 | `08_my-tests` | [Ceballos2025_Figs1-5_organized](https://colab.research.google.com/drive/1bi5faixC0zhdSZrP-m0fdeOQy-MRCzUg) | Seed robustness, input placement (sets A–H), G_h × input set |

Each progression notebook opens with a header giving its dates, phase, what it established and its sources; each section starts with a `Source:` line naming the original notebook and cells.

## How to run

**Replication figures.** Open any notebook in `replication-figures/` in Colab, or locally:

```bash
python -m pip install numpy scipy matplotlib jupyterlab
cd replication-figures
jupyter lab
```

Run all cells. The first cell installs numpy, scipy and matplotlib if they are missing. Each notebook simulates from scratch (1–2 min on a laptop) and writes `png/figN/figN_<panel>.png` and `png/figN/figN_full.png` next to itself. Tested on macOS with Python 3.14, numpy 2.5.4, scipy 1.18.1 and matplotlib 3.11.2.

**Progression notebooks** are a record and are meant to be read with their saved outputs, not rerun. If you do rerun one:

| Notebook | Needs |
|---|---|
| 01, 07, 08 | Colab with Google Drive mounted (Drive paths and caches) |
| 02 | brian2, pandas |
| 03 | pandas, scipy, seaborn |
| 04 | pandas, scipy |
| 05 | pandas, scipy, numba |
| 06 | scipy |

## What I tested

| Variable | Model | Notebook · section | Main observation (from saved outputs) |
|---|---|---|---|
| Input amplitude | Passive two-compartment LIF (NumPy) | 02 · Passive two-compartment: dendritic step and amplitude sweep | Dendritic pulse: 4.09 mV in the dendrite, 3.41 mV at the soma (16.7% attenuation) |
| Input amplitude | Passive two-compartment LIF (Brian2) | 02 · Input amplitude, Brian2 | 0.1 and 0.2 nA give dendrite 1.55 / 3.10 mV, soma 0.44 / 0.88 mV; transfer 0.283 at both (linear) |
| Step amplitude × G_NaP, G_Kdr | One-compartment HHca | `replication-figures/fig1` · 07 §2 | Bursting (CV > 2) only at G_NaP 0.25–0.38 and G_Kdr 5.4–6.0, at the edge of depolarization block |
| Input frequency | Passive two-compartment LIF (Brian2) | 02 · Frequency response section, "Axial Coupling and Frequency-Dependent Attenuation" | Low-pass, no resonance; cutoff 5.7 Hz at g_ax 0.005 µS rising to 7.9 Hz at 0.08 µS |
| Input frequency × I_h | Reduced six-compartment Hines model | 02 · Reduced Hines model | Local and tuft-to-soma impedance peak at 2 Hz passive, 4 Hz with I_h |
| θ vs γ input × I_h × noise | Passive two-compartment LIF (Brian2) | 02 · Frequency response section, "theta vs gamma" | Somatic amplitude 0.137 mV for 8 Hz and 0.015 mV for 40 Hz (passive); I_h and noise change the 8 Hz amplitude by < 0.01 mV |
| Input frequency × G_NaP, G_Kdr | One-compartment HHca | `replication-figures/fig2` · 07 §3 | Low-pass at G_NaP 0.15 and G_Kdr 10; γ resonance at G_NaP 0.35 (peak at 38 Hz) and G_Kdr 5 (44 Hz); little firing at G_NaP 0.5 and G_Kdr 0 |
| Input frequency, SS vs BS | Two-compartment HHca2, fitted | `replication-figures/fig3` · 07 §4 | Default model: SS peak 60 Hz, BS peak 40 Hz (Δf 20 Hz); BS rate higher (ΔA −9.7 Hz) |
| Noise D | One-compartment HHca at rest | 03 · Setup and one-compartment baselines | No spikes up to D 0.5; 4 spikes at D 1.0 |
| Background noise ± I_h | Passive two-compartment LIF (Brian2) | 02 · Frequency response section, "Stochastic Background Input" | Voltage SD barely changes: dendrite 0.417 mV passive, 0.401 mV with I_h |
| Noise seed (5 seeds) | Two-compartment HHca2, fitted | 08 · Seed robustness | SS peak 50–60 Hz, BS peak 30–50 Hz across seeds; mean SS 50 Hz, BS 40 Hz |
| Input location (soma vs dendrite) | Spiking two-compartment LIF | 02 · Spiking two-compartment: theta + gamma input, input target, g_ax sweep | θ + γ at the soma: 42.75 Hz (ISI CV 0.21); at the dendrite: 43.25 Hz (CV 0.17) |
| Input location (soma vs dendrite) | Passive two-compartment LIF (Brian2) | 02 · Axial coupling, dendritic capacitance and input site, Brian2 | Saved as figures only |
| Input location × waveform × G_NaP, G_Kdr | Two-compartment HHca (my build) | 05 · 1A–3E | 10 Hz θ (A = 1) alone gives 0 spikes at soma or dendrite; input to both compartments raises rates (constant input, G_Kdr 10: 19.2 Hz soma, 11.5 Hz dendrite, 56.9 Hz both) |
| Placement of θ and γ background (sets A–H) | Two-compartment HHca2, fitted | 08 · Input location | SS peaks above BS in every set except D (θ dendrite / γ soma: no SS or BS peak); ΔA from −11.5 Hz (B) to +1.2 Hz (C); set F is closest to the fitted drive (Δf 10 Hz, ΔA −9.9 Hz) |
| G_NaP, G_Kdr (step and sine traces) | One-compartment HHca | 04 | Saved as figures only |
| G_NaP, G_Kdr, G_h × input frequency | Two-compartment HHca2, fitted | `replication-figures/fig3` · 07 §4 | Δf changes sign near G_NaP 1.1 and G_Kdr 6; ΔA stays negative across G_Kdr and G_h |
| G_NaP, G_Kdr, G_h × phase locking | Two-compartment HHca2, fitted | `replication-figures/fig4` · 07 §5 | Bursts lock to θ far more than single spikes (PLS 0.85–0.88 vs 0.19–0.37 at G_NaP 0, 0.5 and G_Kdr 10); Cohen's d matches the paper's six starred values |
| G_KA, G_fKCa, G_KM, G_sKCa | One-compartment HHca | `replication-figures/fig5` · 07 §6 | G_KA, G_KM, G_Kdr, G_NaP shift BS rate by 13–17 Hz; G_fKCa and G_sKCa by 0.6 Hz (no calcium entry with G_HCa = 0) |
| G_h with Table 1 conductances | Two-compartment HHca (my build) | 05 · Dendritic I_h sensitivity (last matched-sweeps cell) | G_NaP 0.93, G_Kdr 5.86: 0 spikes at G_h 0, 2, 5 and 8.46 under θ + γ to the dendrite |
| G_h | Two-compartment HHca (first build) | 03 · Coupled vs uncoupled baselines | Rate 20 Hz at G_h 0, 30 Hz at G_h 2–8.46; BS rate fixed at 20 Hz, SS rises from 0 to 10 Hz |
| G_h × input set | Two-compartment HHca2, fitted | 08 · G_h × input sets | Across G_h 0–9, ΔA is nearly flat for each set (Fitted ≈ −11 Hz, F ≈ −10 Hz, H ≈ −4.5 Hz); Δf 0–15 Hz |
| Axial coupling g_ax (EPSP) | Passive two-compartment LIF (NumPy) | 02 · Synaptic EPSP and axial coupling | Transfer ratio 0.044 at 0.005 µS to 0.372 at 0.08 µS; somatic peak time 20.4 ms to 11.4 ms |
| Axial coupling g_ax | Passive two-compartment LIF (Brian2) | 02 · Axial coupling, dendritic capacitance and input site, Brian2 | Transfer 0.283 at 0.02 µS, 0.089 at 0.005 µS |
| Axial coupling g_ac 0 vs 0.2 | Two-compartment HHca at rest | 03 · Two-compartment build | Soma rests at −71.81 mV uncoupled, −71.12 mV coupled |
| Dendritic capacitance | Passive two-compartment LIF (Brian2) | 02 · Axial coupling, dendritic capacitance and input site, Brian2 | 1 to 2 nF lowers somatic ΔV from 0.438 to 0.408 mV |
| E_h | Two-compartment HHca (first build) | 03 · Two-compartment build | With G_h 8.46 the dendrite rests at −89.46 mV for E_h −90 and −49.57 mV for E_h −30 |
| θ + γ together vs alone, G_NaP and G_Kdr | One-compartment HHca | 01 | Single-frequency runs reproduce the 40,000-condition sweep (all 12 checks pass); combined results saved to `data/` as figures and HDF5 |

## Known issues

- **Platform differences.** Colab (Linux) and macOS reruns of the same code and seeds do not give identical numbers for the one-compartment model. Figs 3–4 spike counts are identical. Figs 1, 2 and 5 differ in 3–20% of grid cells (mean < 0.4 Hz, worst 92 Hz in one Fig 1 cell at the depolarization-block edge); the one-compartment model is chaotic there, so floating-point differences grow. `replication-figures/` were verified on macOS against a macOS run of 07.
- **Colab only.** 01, 07 and 08 mount Google Drive and read or cache files there; they run on Colab only.
- **02 cell 59** (Axial Coupling notebook) raises a ValueError; the sweep is rerun in cell 60.
- **02 cell 89** reassigns `amplitude` (a function) to a number, so rerunning earlier cells after it fails.
- **05: 0 spikes with Table 1.** With the paper's Table 1 parameters my two-compartment build gives 0 spikes at every G_h, including 0, so I_h is not the cause. The missing DC drive and θ_p (−35 vs −41) are the most likely causes; not yet tested. Differences from `Golomb_fitted`:

  | Parameter | Build (05) | Golomb_fitted |
  |---|---|---|
  | θ_p | −35 | −41 |
  | I_app (soma / dendrite) | none | 1.0 / 2.28 |
  | D | 0.2 | 9.3 |
  | Dendritic leak | 0.04 | 0.32 |
  | E_h | −90 | −32.9 |
  | τ_h | constant 50 ms | voltage-dependent |
  | fKCa θ_c / δ_c | +30 / −7 | −30 / +7 |
  | G_sKCa | 2.8 | 7.0 |
  | Drive | 10 / 40 Hz, dendrite only | 8 / 43 Hz, both compartments |
  | dt (ms) | 0.025 | 0.1 |

- **06** has one fix: undefined colour names in cell 35 of the source notebook. Otherwise unchanged. 06 and 07 produce identical simulation data.
- **Fig 3 units.** Golomb_fitted and the published figure plot spike counts per 2 s labelled Hz; values in 07 and `replication-figures/fig3` are true Hz (½ height).
- **08, input-location cell (Colab cell 98).** Line 90 ends in a stray `x` after `export(fig, "inputs", "summary")`, typed after the cell last ran; rerunning the cell raises a SyntaxError. Left as is.
- **01** keeps the original configuration string of `CA1_Combined_Theta_Gamma` unchanged.

## References

- Ceballos CC, Chadly N, Lowet E, Pena RFO (2025). Interleaved single and bursting spiking resonance in neurons. *PLOS Comput Biol* 21(5): e1013126. doi:10.1371/journal.pcbi.1013126. Authors' code: github.com/rodrigo-pena-lab/interleaved_resonance (`reference/authors_code_Ceballos2025.ipynb`).
- Golomb D, Yue C, Yaari Y (2006). Contribution of persistent Na+ current and M-type K+ current to somatic bursting in CA1 pyramidal cells: combined experimental and modeling study. *J Neurophysiol* 96(4): 1912–26. The `HHca` soma.
- Lowet E, Sheehan DJ, Chialva U, De Oliveira Pena R, Mount RA, Xiao S, et al. (2023). Theta and gamma rhythmic coding through two spike output modes in the hippocampus during spatial navigation. *Cell Rep* 42(8): 112906. Source of the two-compartment `HHca2` (`reference/Lowet2023_HHca2.ipynb`); fitted version in `reference/Golomb_fitted.ipynb`.
