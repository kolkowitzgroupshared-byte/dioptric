"""Offline-only spectroscopy kernels. No lab-server or acquisition imports.
All times ns, frequencies Hz. Ideal-pulse classical/quantum models, not timing certification.
"""
from dataclasses import dataclass, asdict
import numpy as np
from scipy.linalg import eigh
TREF=6000.
PI2=44.
@dataclass(frozen=True)
class Mask:
    duration_ns: float
    centers_ns: tuple
    axes_deg: tuple=()
    def __post_init__(self):
        if self.duration_ns<=0 or any(x<=0 or x>=self.duration_ns for x in self.centers_ns):
            raise ValueError("Invalid mask")
        if any(b<=a for a,b in zip(self.centers_ns,self.centers_ns[1:])):raise ValueError("Pulse order")
        if self.axes_deg and len(self.axes_deg)!=len(self.centers_ns):raise ValueError("Axes")
@dataclass(frozen=True)
class Control:
    first: Mask
    second: Mask
    lag_ns: float
    def __post_init__(self):
        if self.lag_ns<0:raise ValueError("Negative lag")
    @property
    def active_ns(self):return self.first.duration_ns+self.second.duration_ns+self.lag_ns+4*PI2
    def record(self):return asdict(self)

def response(mask,f_hz):
    f=np.atleast_1d(f_hz).astype(float)
    e=np.r_[0.,mask.centers_ns,mask.duration_ns]*1e-9
    dt=np.diff(e);mid=(e[1:]+e[:-1])/2
    return (np.exp(2j*np.pi*f[:,None]*mid)*np.sinc(f[:,None]*dt)*dt*(-1.)**np.arange(len(dt))).sum(1)/(TREF*1e-9)
def kernels(controls,f_hz):
    f=np.atleast_1d(f_hz);masks=list(dict.fromkeys(m for c in controls for m in (c.first,c.second)))
    y={m:response(m,f) for m in masks}
    A=np.array([(y[c.first].conj()*y[c.second]*np.exp(2j*np.pi*f*(c.first.duration_ns+c.lag_ns+2*PI2)*1e-9)).real for c in controls])
    V1=np.array([abs(y[c.first])**2 for c in controls]);V2=np.array([abs(y[c.second])**2 for c in controls])
    return A,V1,V2
def linear(controls,f,p):return kernels(controls,f)[0]@np.asarray(p)
def gaussian(controls,f,p):
    A,V1,V2=kernels(controls,f);p=np.asarray(p)
    return np.exp(-.5*((V1+V2)@p))*np.sinh(A@p)
def from_protocol(p,n=128):
    masks={k:Mask(v["duration_ns"] if "duration_ns" in v else p["duration_us"]*1000,tuple(v["pulse_centers_ns"]),tuple(v["axes_deg"])) for k,v in p["masks"].items()}
    rows={int(s["sample_id"]):s for s in reversed(p["steps"])}
    return [Control(masks[rows[i]["r"]],masks[rows[i]["s"]],rows[i]["lag_ns"]) for i in range(n)]
# Quantum two-block phase cycling, electron |0>, |1>, nuclear spin-1/2.
# H/h in Hz; full nuclear Hilbert space, ideal instantaneous electron pulses.
I=np.eye(2,dtype=complex);X=np.array([[0,1],[1,0]],complex)
Y=np.array([[0,-1j],[1j,0]],complex);Z=np.diag([1.,-1.]).astype(complex)
def kron_all(xs):
    a=np.ones((1,1),complex)
    for x in xs:a=np.kron(a,x)
    return a
def spinop(n,j,a):return kron_all([a/2 if k==j else I for k in range(n)])
def rotation(theta,phase,dim):
    ph=np.deg2rad(phase);u=np.cos(theta/2)*I-1j*np.sin(theta/2)*(np.cos(ph)*X+np.sin(ph)*Y)
    return np.kron(u,np.eye(dim))
class CentralSpin:
    """Exact ideal-pulse propagation for small clusters; no finite MW, optical, T1, or fitted backaction."""
    def __init__(self,fL,sites,interactions=()):
        # sites=(A_parallel,A_x,A_y) in Hz, sign convention H1=H0+A.I
        n=len(sites)
        if n>4:raise ValueError("Small-cluster limit 4")
        self.dim=2**n;d=self.dim
        h0=np.zeros((d,d),complex);h1=h0.copy()
        for j,(az,ax,ay) in enumerate(sites):
            iz=spinop(n,j,Z);h0+=fL*iz;h1+=(fL+az)*iz+ax*spinop(n,j,X)+ay*spinop(n,j,Y)
        for j,k,J in interactions:
            # simple isotropic interaction J I_j.I_k, Hz
            for a in (X,Y,Z):
                h=J*spinop(n,j,a)@spinop(n,k,a);h0+=h;h1+=h
        self.e0,self.v0=eigh(h0);self.e1,self.v1=eigh(h1);self.cache={}
        self.z=np.kron(Z,np.eye(d))
        self.rho=np.zeros((2*d,2*d),complex);self.rho[:d,:d]=np.eye(d)/d
    def free(self,t_ns):
        t=float(t_ns)
        if t not in self.cache:
            u=np.zeros_like(self.rho);d=self.dim
            for k,(e,v) in enumerate(((self.e0,self.v0),(self.e1,self.v1))):
                u[k*d:(k+1)*d,k*d:(k+1)*d]=(v*np.exp(-2j*np.pi*e*t*1e-9))@v.conj().T
            self.cache[t]=u
        return self.cache[t]
    def block(self,m):
        e=np.r_[0,m.centers_ns,m.duration_ns];u=np.eye(2*self.dim,dtype=complex)
        for j,t in enumerate(np.diff(e)):
            u=self.free(t)@u
            if j<len(m.centers_ns):u=rotation(np.pi,(m.axes_deg or (0,)*len(m.centers_ns))[j],self.dim)@u
        return u
    def phase_cycle(self,c):
        d=self.dim;a=self.block(c.first);b=self.block(c.second)
        prep=rotation(np.pi/2,90,d);end=rotation(np.pi/2,270,d)
        # Instantaneous storage/retrieval rotations, their combined nominal duration
        # included in free interval to reproduce center-to-center classical convention.
        lag=self.free(c.lag_ns+2*PI2)
        val=0.;raw=[]
        for sa in (1,-1):
            for sb in (1,-1):
                u=end@b@rotation(np.pi/2,0 if sb==1 else 180,d)@lag@rotation(np.pi/2,0 if sa==1 else 180,d)@a@prep
                v=float(np.trace(self.z@u@self.rho@u.conj().T).real)
                raw.append(v);val+=sa*sb*(-1)**len(c.first.centers_ns)*v/4
        return val,np.array(raw)
    def predict(self,controls):return np.array([self.phase_cycle(c)[0] for c in controls])
