"""Stimulation, event detection and reproducible run outputs."""
from dataclasses import asdict, replace
from pathlib import Path
import json
import numpy as np
from arch.hhca_2comp import CA1TwoComp, Params

def classify(spikes, isi=14.):
    spikes=np.asarray(spikes,dtype=float)
    if len(spikes)==0: return np.array([]),np.array([])
    starts=np.flatnonzero(np.r_[True,np.diff(spikes)>=isi])
    sizes=np.diff(np.r_[starts,len(spikes)])
    return spikes[starts[sizes==1]],spikes[starts[sizes>=2]]

def simulate(p=None,freq=10.,amplitude=1.,phase=0.,soma_amplitude=0.,out=None):
    p=Params() if p is None else p
    neuron=CA1TwoComp(p)
    n=int(round(p.duration/p.dt)); burn=int(round(p.burn/p.dt))
    t=np.arange(n)*p.dt
    vs=np.empty(n);vd=np.empty(n); gate=np.empty(n)
    spk=[];previous=neuron.y[0]
    for i in range(-burn,n):
        time=i*p.dt
        sine=np.sin(2*np.pi*freq*time/1000.+phase)
        y=neuron.step(soma_amplitude*sine,amplitude*sine)
        if i>=0:
            vs[i],vd[i],gate[i]=y[0],y[9],y[10]
            if previous<=0. and y[0]>0.: spk.append(time)
        previous=y[0]
    singles,bursts=classify(spk)
    isi=np.diff(spk)
    isi_cv=float(np.std(isi)/np.mean(isi)) if len(isi)>1 and np.mean(isi)>0 else 0.
    summary=dict(freq=freq,amplitude=amplitude,soma_amplitude=soma_amplitude,
                 ss_hz=len(singles)/(p.duration/1000),bs_hz=len(bursts)/(p.duration/1000),
                 spike_hz=len(spk)/(p.duration/1000),n_spikes=len(spk),
                 isi_cv=isi_cv,parameters=asdict(p))
    if out is not None:
        out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(out,t=t,vs=vs,vd=vd,hcn_gate=gate,spikes=spk,singles=singles,bursts=bursts)
        out.with_suffix('.json').write_text(json.dumps(summary,indent=2))
    return t,vs,vd,gate,summary

def frequency_sweep(p,frequencies,amplitude=1.,soma_amplitude=0.):
    """Run the paper-style frequency response and return summary dictionaries."""
    rows=[]
    for freq in frequencies:
        _,_,_,_,summary=simulate(
            p,freq=float(freq),amplitude=amplitude,soma_amplitude=soma_amplitude,
        )
        rows.append(summary)
    return rows

def compare_compartments(p=None,freq=10.,amplitude=1.,phase=0.,out_dir=None):
    """Run matched one-compartment and two-compartment Ih controls.

    The one-compartment reference is the same somatic equations with the
    axial conductance disabled; its sinusoid is injected into the soma.
    Both two-compartment cases receive the sinusoid in the dendrite.
    """
    p=Params() if p is None else p
    one=replace(p,Gac=0.,Gld=0.,Gh=0.)
    passive=replace(p,Gh=0.)
    active=replace(p,Gh=8.46)
    cases=(
        ("one_compartment",one,amplitude,0.),
        ("two_compartment_passive_dendrite",passive,0.,amplitude),
        ("two_compartment_active_dendrite",active,0.,amplitude),
    )
    results={}
    for name,params,soma_amplitude,dendrite_amplitude in cases:
        out=None if out_dir is None else Path(out_dir)/f"{name}.npz"
        results[name]=simulate(
            params,freq=freq,amplitude=dendrite_amplitude,phase=phase,
            soma_amplitude=soma_amplitude,out=out,
        )
    return results
