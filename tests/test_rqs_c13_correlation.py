"""Hardware-free protocol and QUA construction tests."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from majorroutines.widefield.rqs_c13_correlation import build_protocol,sequence_args
from servers.timing.sequencelibrary.QM_opx.camera.rqs_c13_correlation import get_seq


def test():
    for t,n,mode in [(6,4,"multisine"),(60,4,"multisine"),(120,8,"multisine"),
                     (6,1,"uniform"),(60,[2,4,8],"uniform")]:
        p=build_protocol(duration_us=t,n_pi=n,n_masks=2,bank_size=256,
                         mask_mode=mode,lag_ns=[200,4200],pi_ns=92,pi2_ns=44)
        for m in p["masks"].values():
            assert 4*sum(m["gaps_cc"])+92*m["n_pi"]==round(t*1000)
            assert min(m["corrected_gaps_cc"])>=4
        assert len(p["steps"])==len(p["pairs"])*2*4
        base=[[[107.72,107.70]],[164],[1.0],[[72.44,73.22]],[88],[1.0],[False],[1]]
        args=sequence_args(p,list(reversed(range(len(p["steps"])))))
        seq,_=get_seq(base,*args,2)
        assert seq is not None
        print("PASS",t,n,mode,"settings",len(p["steps"]),flush=True)
    # Independently check ideal phase cycling, including odd all-X parity.
    rng=np.random.default_rng(37)
    def rx(v,t):
        x,y,z=v
        return np.array([x,y*np.cos(t)-z*np.sin(t),y*np.sin(t)+z*np.cos(t)])
    def ry(v,t):
        x,y,z=v
        return np.array([x*np.cos(t)+z*np.sin(t),y,-x*np.sin(t)+z*np.cos(t)])
    def rz(v,t):
        x,y,z=v
        return np.array([x*np.cos(t)-y*np.sin(t),x*np.sin(t)+y*np.cos(t),z])
    for nr in [1,2,4,5]:
        for ns in [1,4,5]:
            for pa,pb in rng.uniform(-np.pi,np.pi,(30,2)):
                out=0
                for a in [1,-1]:
                    for b in [1,-1]:
                        v=ry([0,0,1],np.pi/2)
                        v=rx(rz(v,pa),nr*np.pi)
                        v=rx(v,a*np.pi/2)
                        v=rx(v,b*np.pi/2)
                        v=rx(rz(v,pb),ns*np.pi)
                        v=ry(v,-np.pi/2)
                        out+=a*b*(-1)**nr*v[2]/4
                assert abs(out-np.sin(pa)*np.sin(pb))<1e-12
    print("PASS ideal phase algebra (even and odd all-X)",flush=True)
def test_analysis():
    from analysis.sc_rqs_work.sc_rqs_c13_correlation import extract,spectrum
    p=build_protocol(duration_us=6,n_pi=4,n_masks=2,bank_size=256)
    assert p["lag_nyquist_hz"]>p["nominal_target_max_hz"]
    p=build_protocol(duration_us=60,n_pi=4,n_masks=2,bank_size=256,
                     pairs=[("P","P"),("R1","R2")],lag_ns=list(range(200,1000201,4000)))
    steps=p["steps"]
    expected=np.array([.2*np.cos(2*np.pi*p["larmor_hz"]*t*1e-9) for t in p["lags_ns"]])
    arr=np.zeros((2,2,4,len(steps),4),float)
    arr[1,:,:,:,::2]=20
    arr[1,:,:,:,1::2]=10
    for j,row in enumerate(steps):
        M=.1+row["weight"]*expected[p["lags_ns"].index(row["lag_ns"])]
        arr[0,:,:,j,:]=15+5*M
    raw=dict(rqs_correlation_protocol=p,counts=arr,step_ind_master_list=[[],[],None,[]])
    G,M,delta,valid=extract(raw)
    assert len(valid)==3 and np.max(np.abs(G-expected))<1e-12
    f,spec=spectrum(G,p["lags_ns"])
    assert abs(f[np.argmax(spec[0,0])]-p["larmor_hz"])<1.1e3
    print("PASS adaptive lag, synthetic SCC/phase extraction, frequency FFT",flush=True)


if __name__=="__main__":
    test()
    test_analysis()
