# Ceballos 2025 — source-reconciled CA1 reconstruction

**Status: research reconstruction, NOT a verified exact reproduction of Figure 3.**

## Sources
- Paper: https://doi.org/10.1371/journal.pcbi.1013126
- Published single-compartment notebook: https://github.com/rodrigo-pena-lab/interleaved_resonance/blob/main/code.ipynb

## Evidence and open questions
- Published notebook: somatic HHca gating/current equations, RK4, synaptic state `s`, and optional `sie`/`soe`. The reconstruction omits synaptic gating because sinusoidal-current experiments do not require it. Therefore it is not bitwise identical to HHca.
- Paper Methods: Gl .04, NaT 35, NaP .9, KDR 5.8, KA 2.8, KM 2.4, HCa .17, fKCa 9.05, sKCa 2.8, h 8.46; theta_p -35, sigma_r 19, theta_c +30, sigma_c -7, axial .2.
- Supplementary Fig D: fixed reference NaP .93, KDR 5.86, h 8.46 (used as defaults here).
- Table 1: Ih = gh*t*(V-EK); model defaults Eh=-90 **literally**, though HCN is ordinarily a mixed-cation inward current. Alternative Eh=-30 must be marked experimental.
- Table 1: tau_h gate expression was transcribed from extracted text; check typeset table visually before claiming exact equivalence.
- **Conflict**: Table 1 lists sigma_b = 15 mV; Methods and published HHca code use sigma_b=-6 mV. The reconstruction uses -6 pending author clarification.
- Dendritic leak Gld=.04 is an **assumption**, not verified in Table 1.
- Dendritic noise Dd=0 is an **assumption**; Table 1 specifies D=9.6e-6 without compartment-specific allocation.
- Equal compartment capacitance and equal current-density coupling are simplifying assumptions: morphology/area ratios are not established here.
- Table 1 lists theta/gamma amplitudes 1 and 2 and Iapp=1; phase, compartment-specific injection routing and Figure 3 panel-specific conditions require separate confirmation.
- Spike events are upward 0 mV crossings; the published notebook's detector may differ. Burst is >=2 spikes with consecutive ISI <14 ms, counted once.

## Run
Open `01_CA1_Figure3.ipynb` in VS Code and run cells top-to-bottom. `pip install numpy matplotlib ipykernel` if needed. Start with 2 short runs; do not launch the full sweeps before checking voltage and HCN behavior.

For a matched comparison of the soma-only reference, a two-compartment model
with a passive dendrite, and a two-compartment model with the added active
`Ih` dendrite, run:

```python
from protocols import compare_compartments
comparison = compare_compartments(Params(duration=1000., burn=200., D=0., Dd=0.))
for name, (_, vs, vd, _, summary) in comparison.items():
    print(name, summary["spike_hz"], vs.mean(), vd.mean())
```

The one-compartment case injects the sinusoid into the soma. The two-compartment
cases inject it into the dendrite. The somatic equations and channel parameters
come from `CA1_two_compartment_Fig3C.ipynb`; the active case adds the notebook's
`Ih` gate and dendritic current balance with `Gh=8.46`. Differences therefore
include geometry and stimulus location; this is a model-consistency check, not
validation against the paper's figure by itself.

The expanded comparison notebook also runs Figure 3-style sweeps over `GNaP`,
`GKDR`, and `Gh`, and reports separate single-spike/burst rates. With the
literal `Eh=-90` convention, the current reconstruction produced no spikes in
most active-dendrite sweep conditions, while the `Gh=0` control did. The
notebook therefore includes an explicit `Eh=-30` diagnostic as an alternative
hypothesis; it does not silently treat that alternative as the published
parameterization.
