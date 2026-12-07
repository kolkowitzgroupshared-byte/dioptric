"""Four measured ODMR orientations from the Oct 13 300-NV field scans.
Run in the Dioptric environment. Read-only input; output PDF/PNG/CSV locally.
Refits the four representative spectra with consistent GHz units.
All-300 orientation assignments remain provisional, based on legacy center tables.
Reproduces the repository's SCC
normalization for the four representative measured spectra.
"""
from pathlib import Path
import sys, json, csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.optimize import linear_sum_assignment, least_squares
from scipy.special import voigt_profile
from utils import kplotlib as kpl
kpl.init_kplotlib()

# ---------------- USER CONFIGURATION ----------------
ROOT = Path(r"\\192.168.0.197\G\nvdata\pc_Purcell\branch_master")
REPO = Path(r"C:\Users\matth\GitHub\dioptric")
ESR_STEMS = ["2026_10_13-07_05_10-johnson-nv0_2026_10_02",
             "2026_10_13-02_53_21-johnson-nv0_2026_10_02"]
FIT_FOLDER = "20261013_121247_" + "_".join(ESR_STEMS)
SUBSET_STEM = "2026_11_29-17_32_35-johnson-nv0_2026_10_02"
SUBSET_ESR = "2026_10_15-07_28_21-johnson-nv0_2026_10_02"
SUBSET_FIT_FOLDER = "20261015_121629_" + SUBSET_ESR
B_VEC_G = np.array([-10.12, -27.02, 11.82])  # previously reported crystal-frame vector
D_MHZ = 2870.0
GAMMA_MHZ_G = 2.8025
MAX_PAIR_ERROR_MHZ = 8.0  # Euclidean error in the two resonance frequencies
MAX_COORD_ERROR_PX = 0.1
# Original 300-NV indices; set None to select by saved peak SNR automatically.
REPRESENTATIVES = [259, 133, 175, 161]
SHOW = True
OUT = Path(__file__).resolve().parent / "odmr_four_orientations_output"
# -----------------------------------------------------
AXES = np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]],float)/np.sqrt(3)
AXIS_LABELS = ["[111]", "[1,-1,-1]", "[-1,1,-1]", "[-1,-1,1]"]
COLORS = ["#3674AF", "#D89A29", "#189576", "#B44470"]
PAGE = (13,9)


def metadata(stem, routine):
    path = ROOT / routine / stem[:7] / (stem + '.txt')
    with path.open(encoding='utf-8') as fh:
        raw = json.load(fh)
    return path, raw


def coords(raw):
    return np.array([nv['coords']['pixel'] for nv in raw['nv_list']],float)


def match_coordinates(reference, target):
    # Names may be reassigned after filtering the NV list.
    dist = np.linalg.norm(target[:,None,:]-reference[None,:,:],axis=-1)
    row,col = linear_sum_assignment(dist)
    if len(row)!=len(target) or np.max(dist[row,col])>MAX_COORD_ERROR_PX:
        raise ValueError('Cannot establish unique NV identities by camera coordinates')
    result=np.empty(len(target),int); result[row]=col
    return result


def predicted_resonances():
    sx=np.array([[0,1,0],[1,0,1],[0,1,0]],float)/np.sqrt(2)
    sz=np.diag([1.,0.,-1.]); bp=AXES@B_VEC_G
    bt=np.sqrt(np.maximum(0,B_VEC_G@B_VEC_G-bp**2))
    lines=[]
    for p,t in zip(bp,bt):
        ev=np.linalg.eigvalsh(D_MHZ*(sz@sz)+GAMMA_MHZ_G*(p*sz+t*sx))
        lines.append(ev[1:]-ev[0])
    return bp,np.array(lines)/1000


def read_fits(folder, n):
    file=ROOT.parent / "branch_sc_analysis" / "resonance" / "sc_resonance_analysis_optimized"/'resonance_analysis'/folder/'fit_parameters_all.csv'
    rows=[None]*n
    with file.open(newline='',encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            i=int(r['nv_index'])
            if not 0<=i<n or rows[i] is not None: raise ValueError('Unexpected fit indices')
            rows[i]=r
    if any(r is None for r in rows): raise ValueError('Missing fit rows')
    return rows


def classify(rows,pred):
    lines=np.array([[float(r['f1']),float(r['f2'])] for r in rows])
    ok=np.array([r['success'].lower()=='true' for r in rows]) & np.isfinite(lines).all(1)
    ds=np.linalg.norm((lines[:,None,:]-pred[None,:,:])*1000,axis=-1)
    ds[~ok]=np.inf
    rank=np.argsort(ds,axis=1); near=rank[:,0]; err=ds[np.arange(len(rows)),near]
    group=np.where(ok & (err<=MAX_PAIR_ERROR_MHZ),near,-1)
    margin=np.full(len(rows),np.nan); margin[ok]=ds[ok,rank[ok,1]]-err[ok]
    return lines,group,err,margin


def pick_representatives(rows,groups,err):
    if REPRESENTATIVES is not None:
        ids=np.array(REPRESENTATIVES,int)
        if len(ids)!=4 or np.any(groups[ids]!=np.arange(4)):
            raise ValueError('Configured representatives do not match all four orientation groups')
        return ids
    ids=[]
    for k in range(4):
        cand=np.flatnonzero(groups==k)
        if not len(cand): raise ValueError(f'No verified representative for O{k+1}')
        score=np.array([float(rows[i]['snr_peak']) for i in cand]);score[~np.isfinite(score)]=-np.inf
        ids.append(cand[np.argmax(score)])
    return np.asarray(ids)


def load_measured_spectra(ids,reference):
    sys.path.insert(0,str(REPO))
    from utils import widefield
    from analysis import sc_resonance_analysis_optimized as ra
    sig=[];ref=[];freq=None;total_runs=0
    for stem in ESR_STEMS:
        path,raw=metadata(stem,'resonance')
        if not np.array_equal(coords(raw),coords(reference)):
            raise ValueError('300-NV scan coordinate order differs')
        f=np.asarray(raw['freqs'],float)
        if freq is None: freq=f
        elif not np.array_equal(freq,f): raise ValueError('Frequency grids differ')
        valid=np.flatnonzero([v is not None for v in raw['step_ind_master_list']]);total_runs+=len(valid)
        with np.load(path.with_suffix('.npz')) as z:
            c=z['counts'][0,ids]
        s,r=ra.split_blocks(c[:,valid],int(raw['num_steps']))
        sig.append(s);ref.append(r)
    s=np.concatenate(sig,axis=1).astype(np.float32)
    r=np.concatenate(ref,axis=1).astype(np.float32)
    # Same dynamic charge-state threshold and normalization as the source fit.
    # Repository floors the reference contrast at 0.03; normalized values
    # can exceed [0,1] and are not calibrated probabilities.
    y,e=widefield.process_counts([reference['nv_list'][i] for i in ids],s,r,threshold=True)
    return freq,y,e,total_runs,s.shape[1]*s.shape[-1]


def two_voigt_ghz(f, a1, a2, f1, f2, width, bg):
    """All frequencies and both Voigt widths in GHz; amplitudes are peak heights."""
    norm = voigt_profile(0., width, width)
    return bg + a1*voigt_profile(f-f1,width,width)/norm + a2*voigt_profile(f-f2,width,width)/norm


def refit_spectrum(f, y, e, centers):
    """Fit the actual measured samples; saved centers are initialization only.
    Prevent unresolved, arbitrarily high spikes between coarse frequency samples.
    Width is a shared Gaussian sigma and Lorentzian HWHM, not FWHM.
    """
    f,y,e=map(lambda v:np.asarray(v,float),(f,y,e))
    valid=np.isfinite(f)&np.isfinite(y)&np.isfinite(e)&(e>0)
    f,y,e=f[valid],y[valid],e[valid]
    if len(f)<8: raise ValueError('Too few valid ESR samples')
    step=float(np.median(np.diff(f)))
    width_min=step/2.0; width_max=0.020
    span=max(float(np.ptp(y)),0.01); bg=float(np.median(y)); mid=float(np.mean(centers))
    lower=np.array([0,0,f.min(),mid,width_min,y.min()-span])
    upper=np.array([2*span,2*span,mid,f.max(),width_max,y.max()])
    best=None
    for w in [width_min*1.05,0.004,0.007,0.012]:
        x=np.array([span,span,*centers,w,bg]); x=np.clip(x,lower+1e-10,upper-1e-10)
        res=least_squares(lambda p:(two_voigt_ghz(f,*p)-y)/e,x,bounds=(lower,upper),max_nfev=3000)
        if res.success and (best is None or res.cost<best.cost):best=res
    if best is None:raise RuntimeError('Representative ESR refit failed')
    return best.x,2*best.cost/max(1,len(f)-6)


def plot_geometry(ax,bp):
    # Unit vector axes and an actual (100) plane: crystal x = 0.
    plane=[[0,-.85,-.85],[0,.85,-.85],[0,.85,.85],[0,-.85,.85]]
    ax.add_collection3d(Poly3DCollection([plane],facecolor='#B0BEC5',alpha=.17,edgecolor='gray'))
    for k,n in enumerate(AXES):
        ax.quiver(0,0,0,*n,color=COLORS[k],linewidth=2.3,arrow_length_ratio=.12)
        ax.plot(*np.stack([-n,n]).T,color=COLORS[k],alpha=.25,linestyle=':')
        ax.text(*(1.13*n),f'O{k+1}',color=COLORS[k],weight='bold')
    b=B_VEC_G/np.linalg.norm(B_VEC_G)
    ax.quiver(0,0,0,*b,color='black',linewidth=3,arrow_length_ratio=.15)
    ax.text(*(1.18*b),'B',weight='bold')
    ax.set(xlim=(-1.15,1.15),ylim=(-1.15,1.15),zlim=(-1.15,1.15),xlabel='[100]',ylabel='[010]',zlabel='[001]',title='Crystal frame | shaded (100) surface')
    ax.set_box_aspect((1,1,1));ax.view_init(23,35)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    _,raw=metadata(ESR_STEMS[0],'resonance');xy=coords(raw);n=len(xy)
    _,subset=metadata(SUBSET_STEM,'rqs_c13_correlation');sub=match_coordinates(xy,coords(subset))
    _,sub_esr=metadata(SUBSET_ESR,'resonance');sub_to_esr=match_coordinates(coords(sub_esr),coords(subset))
    bp,pred=predicted_resonances()
    rows=read_fits(FIT_FOLDER,n);lines,g,err,margin=classify(rows,pred)
    sr=read_fits(SUBSET_FIT_FOLDER,len(sub_esr['nv_list']));sl,sg,se,sm=classify(sr,pred)
    ids=pick_representatives(rows,g,err)
    f,y,e,nruns,nshots=load_measured_spectra(ids,raw)
    refits=[refit_spectrum(f,y[k],e[k],lines[i]) for k,i in enumerate(ids)]
    refit_params=np.array([r[0] for r in refits])
    refit_chi2=np.array([r[1] for r in refits])
    print("Corrected representative fits [amp1, amp2, f1, f2, width, background]:",refit_params)
    dense=np.linspace(f.min(),f.max(),1400)
    # Figure 1: actual individual ESR measurements, not simulated curves.
    fig1,axs=plt.subplots(2,2,figsize=PAGE,sharex=True,layout='constrained')
    for k,(ax,i) in enumerate(zip(axs.flat,ids)):
        c=COLORS[k];r=rows[i]
        ax.errorbar(f,y[k],yerr=e[k],fmt='o',ms=3.4,capsize=2,color=c,label='Measured normalized SCC ± shot SEM')
        pars=refit_params[k]
        curve=two_voigt_ghz(dense,*pars)
        ax.plot(dense,curve,color='0.2',lw=1.6,label='Corrected two-Voigt refit')
        for j,line in enumerate(pars[2:4]):ax.axvline(line,color=c,ls='--',alpha=.8,label='Refitted centers' if j==0 else None)
        lo=min(np.min(y[k]-e[k]),np.min(curve));hi=max(np.max(y[k]+e[k]),np.max(curve));pad=.08*max(hi-lo,.1)
        ax.set_ylim(lo-pad,hi+pad)
        ax.set_title(f'O{k+1}  {AXIS_LABELS[k]}  |  original NV {i}\n{pars[2]:.5f}, {pars[3]:.5f} GHz   |   $B_\\parallel$ = {bp[k]:+.2f} G', fontsize=15)
        ax.set_ylabel('Normalized SCC signal');ax.set_xlabel('Microwave frequency (GHz)');ax.grid(alpha=.15);ax.legend(fontsize=8,loc='best')
    fig1.suptitle(f'Four representative measured ESR spectra',fontsize=18)
    # Figure 2: full field, measured branches, spatial map, selected subset.
    fig2=plt.figure(figsize=PAGE,layout='constrained');gs=fig2.add_gridspec(2,2)
    ax=fig2.add_subplot(gs[0,0],projection='3d');plot_geometry(ax,bp)
    ax=fig2.add_subplot(gs[0,1]);valid=g>=0
    for k in range(4):
        m=g==k;ax.scatter(lines[m,0],lines[m,1],s=18,alpha=.65,c=COLORS[k],label=f'O{k+1} ({m.sum()})')
        ax.scatter(*pred[k],marker='x',c=COLORS[k],s=95,lw=2.3)
    ax.scatter(lines[~valid,0],lines[~valid,1],c='0.75',s=10,label=f'Unassigned ({sum(~valid)})')
    ax.set(xlabel='Lower fitted ESR (GHz)',ylabel='Upper fitted ESR (GHz)',title='300 legacy fit pairs | × spin-1 prediction');ax.legend(fontsize=8);ax.grid(alpha=.15)
    ax=fig2.add_subplot(gs[1,0]);ax.scatter(xy[~valid,0],xy[~valid,1],s=12,c='0.8')
    for k in range(4):
        m=g==k;ax.scatter(xy[m,0],xy[m,1],s=17,c=COLORS[k],label=f'O{k+1}')
    ax.scatter(*xy[sub].T,s=35,facecolors='none',edgecolors='black',lw=.7,label='119-NV subset')
    ax.set(xlabel='Camera x (px)',ylabel='Camera y (px)',title='Original 300 NVs | rings: selected subset');ax.invert_yaxis();ax.set_aspect('equal');ax.legend(fontsize=8,ncol=3)
    ax=fig2.add_subplot(gs[1,1]);x=np.arange(5);allcounts=[sum(g==k) for k in [0,1,2,3,-1]];matched=[sum(g[sub]==k) for k in [0,1,2,3,-1]];dedicated=[sum(sg[sub_to_esr]==k) for k in [0,1,2,3,-1]]
    for dx,v,label in [(-.24,allcounts,'300-NV fit'),(0,matched,'119 mapped to 300 fit'),(.24,dedicated,'119 dedicated ESR fit')]:
        bars=ax.bar(x+dx,v,.23,label=label);ax.bar_label(bars,fontsize=8,padding=2)
    ax.set(xticks=x,xticklabels=['O1','O2','O3','O4','Unassigned'],ylabel='NV count',title='Provisional assignments from legacy fit centers');ax.legend(fontsize=8);ax.set_ylim(0,max(allcounts+dedicated)*1.25)
    fig2.suptitle(f'B = {B_VEC_G.tolist()} G | |B| = {np.linalg.norm(B_VEC_G):.2f} G\nAssignment tolerance = {MAX_PAIR_ERROR_MHZ:g} MHz (two-line distance); axis labels conditional on crystal convention',fontsize=15)
    # Save actual measured spectra and fitted center metadata for sharing.
    np.savez_compressed(OUT/'four_measured_esr_spectra.npz',frequency_GHz=f,normalized_scc=y,shot_sem=e,original_nv_indices=ids,fit_centers_GHz=refit_params[:,2:4],legacy_fit_centers_GHz=lines[ids],refit_params=refit_params,refit_reduced_chi2=refit_chi2,axes=AXES,B_vec_G=B_VEC_G,predicted_centers_GHz=pred)
    subset_index={i:j for j,i in enumerate(sub)}
    with (OUT/'orientation_assignments_300.csv').open('w',newline='') as fh:
        w=csv.writer(fh);w.writerow(['original_nv_index','camera_x','camera_y','fit_low_GHz','fit_high_GHz','orientation','pair_error_MHz','nearest_margin_MHz','subset_index','dedicated_subset_orientation'])
        for i in range(n):
            j=subset_index.get(i);w.writerow([i,*xy[i],*lines[i],f'O{g[i]+1}' if g[i]>=0 else 'unassigned',err[i],margin[i],'' if j is None else j,'' if j is None else (f'O{sg[sub_to_esr[j]]+1}' if sg[sub_to_esr[j]]>=0 else 'unassigned')])
    with PdfPages(OUT/'four_orientations_measured_ESR.pdf') as pdf:
        pdf.savefig(fig1);pdf.savefig(fig2)
    fig1.savefig(OUT/'four_representative_ESR.png',dpi=240);fig2.savefig(OUT/'field_and_orientation_map.png',dpi=240)
    print('Original 300 counts:',allcounts,'Mapped subset:',matched,'Dedicated subset:',dedicated)
    print('Representative original NVs:',ids.tolist());print('Saved to',OUT)
    if SHOW:
        if plt.get_backend().lower()=='agg':print('Noninteractive backend: saved plots; select GUI backend before importing pyplot to display.')
        else:plt.show()
    else:plt.close('all')

if __name__=='__main__':main()
