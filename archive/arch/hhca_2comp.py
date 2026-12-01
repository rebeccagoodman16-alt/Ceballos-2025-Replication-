"""CA1 one-/two-compartment model based on the source notebook.
Soma currents follow published HHca; dendrite and coupling are an explicit reconstruction.
Not an exact verified reproduction of the unpublished two-compartment source.
Units: mV, ms, uF/cm2, mS/cm2, uA/cm2.
"""
from dataclasses import dataclass, asdict
import numpy as np

@dataclass
class Params:
    C: float=1.; Gl: float=.05; EL: float=-70.; ENa: float=55.; EK: float=-90.; ECa: float=120.
    Gna: float=35.; Gnap: float=.93; Gkdr: float=5.86; Ga: float=1.4
    Gm: float=1.; Gca: float=0.; Gc: float=10.; Gsahp: float=5.
    Gac: float=.2; Gld: float=0.; Gh: float=8.46
    Eh: float=-90.
    Iapp: float=0.; D: float=.1; Dd: float=0.
    theta_p: float=-35.; sigma_r: float=10.; theta_c: float=-30.; sigma_c: float=7.
    theta_b: float=-80.; sigma_b: float=-6.
    dt: float=.1; duration: float=4000.; burn: float=500.; seed: int=1

class CA1TwoComp:
    def __init__(self, params=None):
        self.p=params if params is not None else Params()
        self.rng=np.random.default_rng(self.p.seed)
        self.y=np.array([-72.,0.,0.,0.,0.,0.,0.,.0001,0.,-72.,0.],dtype=float)
        self.y[-1]=self.hinf(-72.)
    @staticmethod
    def sig(v,theta,slope):
        return 1./(1.+np.exp(np.clip(-(v-theta)/slope,-700,700)))
    def hinf(self,v): return 1./(1.+np.exp(np.clip((v+84.)/10.2,-700,700)))
    def rhs(self,y,stim_s=0.,stim_d=0.):
        p=self.p
        v,h,n,b,z,r,c,ca,q,vd,t=y
        m=self.sig(v,-30,9.5); a=self.sig(v,-50,20)
        Il=p.Gl*(v-p.EL); Ina=p.Gna*m**3*h*(v-p.ENa)
        Inap=p.Gnap*self.sig(v,p.theta_p,3)*(v-p.ENa)
        Ikdr=p.Gkdr*n**4*(v-p.EK)
        IA=p.Ga*a**3*b*(v-p.EK); IM=p.Gm*z*(v-p.EK)
        Ica=p.Gca*r**2*(v-p.ECa)
        ca_safe=max(ca,1e-12)  # protect algebraic gates; do not clamp differential state
        Ic=p.Gc*(ca_safe/(ca_safe+6.))*c*(v-p.EK)
        Isahp=p.Gsahp*q*(v-p.EK)
        Iac=p.Gac*(v-vd)
        Ih=p.Gh*t*(vd-p.Eh)
        dv=(p.Iapp+stim_s-Il-Ina-Inap-Ikdr-IA-IM-Ica-Ic-Isahp-Iac)/p.C
        dvd=(stim_d-p.Gld*(vd-p.EL)-Ih+Iac)/p.C
        tauh=.1+.75*self.sig(v,-40.5,-6.)
        taun=.1+.5*self.sig(v,-27.,-15.)
        # Source notebook HCN tau expression.
        taut=1./(np.exp(np.clip(-17.9-.116*vd,-700,700))+np.exp(np.clip(-1.84+.09*vd,-700,700)))+.1
        return np.array([dv,(self.sig(v,-45,-7)-h)/tauh,
            (self.sig(v,-35,10)-n)/taun,(self.sig(v,p.theta_b,p.sigma_b)-b)/15.,
            (self.sig(v,-39,5)-z)/75.,(self.sig(v,-20,p.sigma_r)-r)/1.,
            (self.sig(v,p.theta_c,p.sigma_c)-c)/2.,-.13*Ica-ca/13.,
            ((ca_safe**4/(ca_safe**4+16.))-q)/450.,dvd,(self.hinf(vd)-t)/taut])
    def step(self,stim_s=0.,stim_d=0.):
        y=self.y; dt=self.p.dt
        k1=self.rhs(y,stim_s,stim_d)
        k2=self.rhs(y+dt*k1/2,stim_s,stim_d)
        k3=self.rhs(y+dt*k2/2,stim_s,stim_d)
        k4=self.rhs(y+dt*k3,stim_s,stim_d)
        self.y=y+dt*(k1+2*k2+2*k3+k4)/6
        self.y[0]+=self.rng.normal()*np.sqrt(2*self.p.D*dt)
        self.y[9]+=self.rng.normal()*np.sqrt(2*self.p.Dd*dt)
        if not np.all(np.isfinite(self.y)):
            raise FloatingPointError('Nonfinite state: check kinetics, dt, reversal potentials')
        return self.y
