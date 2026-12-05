"""Illustrated RQS analysis guide, expanded derivation and storage-delay mapping.
No hardware access; all measured examples synthetic.
Run: python -m analysis.sc_rqs_work.sc_generate_rqs_analysis_guide --outdir <NAS directory>
Exports the PDF and nine full-page PNGs by default (300 DPI).
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.optimize import lsq_linear
from matplotlib.colors import TwoSlopeNorm

MASKS=np.array([[3.602,4.962],[2.122,3.882],[1.202,5.762],[1.122,4.882],[5.442,5.762]])
LAGS=[[3,9,10,13,23,24,30,39,56,110,113],[0,1,2,5,6,7,11,12,15,16,17,20,21,22,26,27,28,31,32,35,36,37,38,41,42,47,50,53,58,64,65,114,116,119],[4,8,14,19,25,37,40,43,49,55,111,117],list(range(51))+[52,55,56,58,59,111,112,113,116,117],[7,11,22,25,28,36,39,42,53,115]]
F=np.arange(1,55)*8.2
T=6.; PI2=.044
COL=['#2563a6','#087f75','#8960a5','#bd7828','#be527c']
INK='#172b42'; MUT='#51657a'; BG='#f4f7fa'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':INK,'text.color':INK,'axes.titlesize':12,'axes.titleweight':'bold','pdf.fonttype':42,'axes.grid':True,'grid.alpha':.16})

def filters(f):
    f=np.asarray(f); result=[]
    for p in MASKS:
        e=np.r_[0,p,T];dt=np.diff(e);mid=(e[:-1]+e[1:])/2
        y=(np.exp(2j*np.pi*f[:,None]*mid/1000)*np.sinc(f[:,None]*dt/1000)*dt*np.array([1,-1,1])).sum(axis=1)/T
        result.append(abs(y)**2)
    return np.asarray(result)

def matrix(f):
    H=filters(f);return np.concatenate([H[i]*np.cos(2*np.pi*np.asarray(f)[None,:]*(T+2*PI2+.2+np.array(l)[:,None])/1000) for i,l in enumerate(LAGS)])
A=matrix(F); Ac=A-A.mean(axis=0);sv=np.linalg.svd(Ac,compute_uv=False);assert A.shape==(128,54)
D=np.diff(np.eye(len(F)),n=2,axis=0)
X=np.c_[np.ones(len(A)),A]

def fit(y,lam):
    aug=np.vstack([X,np.sqrt(lam)*np.linalg.norm(A,2)*np.c_[np.zeros(len(D)),D]])
    sol=lsq_linear(aug,np.r_[y,np.zeros(len(D))],bounds=(np.r_[-np.inf,np.zeros(len(F))],np.full(55,np.inf)),tol=1e-10)
    assert sol.success
    return sol.x

def page(i,title,sub):
    fig=plt.figure(figsize=(13.33,7.5),facecolor='white')
    fig.text(.055,.95,'PURCELL  /  RANDOMIZED QUANTUM SENSING',fontsize=11,color=COL[0],weight='bold')
    fig.text(.055,.89,title,fontsize=25,weight='bold')
    fig.text(.055,.84,sub,fontsize=12,color=MUT)
    fig.add_artist(plt.Line2D([.055,.945],[.81,.81],transform=fig.transFigure,color='#d7e1ea'))
    fig.text(.055,.035,'Illustrative analysis • 6 µs sensing blocks • 31.2 G • ideal instantaneous-pulse model',fontsize=9,color=MUT)
    fig.text(.945,.035,f'{i:02d} / 09',ha='right',fontsize=10,color=MUT)
    return fig

def txt(fig,x,y,t,size=12,**kw): fig.text(x,y,t,fontsize=size,**kw)
def box(fig,x,y,w,h,title,body):
    from matplotlib.patches import FancyBboxPatch
    fig.add_artist(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.009,rounding_size=.008',transform=fig.transFigure,fc=BG,ec='#d7e1ea',lw=.8,zorder=-1))
    txt(fig,x+.015,y+h-.035,title,13,weight='bold',va='top');txt(fig,x+.015,y+h-.079,body,11,va='top',linespacing=1.5)

PAGE_NAMES = (
    "photon_counts_to_correlation",
    "randomized_mask_filters",
    "magnetic_phase_to_frequency_response",
    "storage_delay_and_block_separation",
    "continuous_spectrum_to_matrix",
    "frequency_information_from_delay",
    "sensitivity_matrix",
    "forward_model_and_inverse_reconstruction",
    "regularization_and_validation",
)

def save_page(pdf, fig, png_dir, png_dpi):
    """Save the same full-page figure to the PDF and, optionally, a PNG."""
    pdf.savefig(fig)
    index = pdf.get_pagecount()
    if png_dir is not None:
        png_path = png_dir / f"RQS_analysis_page_{index:02d}_{PAGE_NAMES[index-1]}.png"
        fig.savefig(png_path, dpi=png_dpi, facecolor=fig.get_facecolor(),
                    transparent=False, bbox_inches=None)
    plt.close(fig)

def derivation_pages(pdf, png_dir, png_dpi):
    # Page 3: derive the kernel, not just state it.
    fig=page(3,'From magnetic phase to the frequency response',
             'Start with the Bloch-sphere result. A single random-phase sinusoidal field is enough to derive the kernel.')
    txt(fig,.065,.752,'1  Two filtered magnetic phases',14,weight='bold',color=COL[0])
    txt(fig,.065,.677,r'$G_m(d)\simeq\langle\phi_1\phi_2\rangle,\qquad \phi_1=\gamma_e\int_0^T y_m(t)B(t)\,dt,\qquad \phi_2=\gamma_e\int_0^T y_m(t\prime)B(t\prime+d)\,dt\prime$',18)
    txt(fig,.065,.592,'2  Substitute one spectral component with a random initial phase',14,weight='bold',color=COL[0])
    txt(fig,.065,.521,r'$B(t)=B_0\cos(2\pi ft+\theta),\qquad \langle B(t)B(t\prime+d)\rangle=\frac{B_0^2}{2}\cos[2\pi f(d+t\prime-t)]$',18)
    txt(fig,.065,.437,'3  Insert into the phase product and factor the two integrals',14,weight='bold',color=COL[0])
    txt(fig,.065,.366,r'$G_m(d)\simeq\frac{\gamma_e^2 B_0^2}{2}\,\mathrm{Re}\left[e^{i2\pi fd}\,Y_m^*(f)Y_m(f)\right]$',21)
    txt(fig,.065,.29,r'$Y_m(f)=\int_0^T y_m(t)e^{i2\pi ft}\,dt,\qquad Y_m^*Y_m=|Y_m|^2$',17)
    txt(fig,.065,.209,r'$G_m(d)\simeq\left(\gamma_e^2T^2B_0^2/2\right)\,|Y_m(f)/T|^2\cos(2\pi fd)=P(f)A_m(f,d)$',21)
    txt(fig,.065,.083,'P(f) is the unknown phase-variance power; A is the known filter power times the delay-dependent cosine.\nAssumptions: stationary classical field, uniform random initial phase, weak accumulated phases, identical masks, ideal control.',11.5,color=MUT,linespacing=1.45)
    save_page(pdf, fig, png_dir, png_dpi)

    # Page 4: timing convention and delay-dependent row construction.
    fig=page(4,'Where the storage delay enters',
             'The reconstruction uses the separation between block starts, not the storage wait alone.')
    from matplotlib.patches import Rectangle
    ax=fig.add_axes([.065,.48,.87,.28]);ax.set(xlim=(-.5,18.5),ylim=(-1.4,2.1));ax.axis('off')
    # Schematic widths deliberately not to scale: intermediate pi/2 pulses are drawn large enough to see.
    for x,label in [(0,'Block 1'),(12,'Block 2')]:
        ax.add_patch(Rectangle((x,0),5,1,fc='#e5eef7',ec=COL[0],lw=1.5));ax.text(x+2.5,.78,label,ha='center',weight='bold')
        for u in [1.3,3.8]:ax.vlines(x+u,.08,.53,color=COL[0],lw=5)
        ax.text(x+2.5,.22,r'$\phi_1$' if x==0 else r'$\phi_2$',ha='center',fontsize=14)
    for x,label in [(5,'Store'),(11,'Retrieve')]:
        ax.add_patch(Rectangle((x,0),1,1,fc='#d9eae7',ec=COL[1]));ax.text(x+.5,1.16,label,ha='center',fontsize=11);ax.text(x+.5,.44,r'$\pi/2$',ha='center',fontsize=12)
    ax.add_patch(Rectangle((6,0),5,1,fc='#faf0e0',ec=COL[3],ls='--'));ax.text(8.5,.48,r'$\Delta_j$',ha='center',fontsize=19,color=COL[3]);ax.text(8.5,1.16,'Storage wait',ha='center',color=COL[3],weight='bold')
    for a,b,y,l in [(0,5,-.28,r'$T=6\ \mu s$'),(6,11,-.28,r'$\Delta_j$'),(0,12,-.93,r'$d_j=T+\Delta_j+2t_{\pi/2}$')]:
        ax.annotate('',xy=(b,y),xytext=(a,y),arrowprops=dict(arrowstyle='<->',color=INK,lw=1.2));ax.text((a+b)/2,y-.16,l,ha='center',va='top',fontsize=13)
    txt(fig,.065,.415,r'$t_{\pi/2}=44\ \mathrm{ns},\qquad d_j=\Delta_j+6.088\ \mu\mathrm{s}$',21)
    txt(fig,.065,.342,r'$A_{jk}=F_{m_j}(f_k)\cos(2\pi f_k d_j)$',23,color=COL[0])
    txt(fig,.065,.263,'Same mask, same filter power. Change only the storage wait and the cosine changes.',13,weight='bold')
    txt(fig,.065,.205,'Actual storage waits are 0.2 µs + integer multiples of 1 µs. The selected maximum is 119.2 µs.',12)
    txt(fig,.065,.151,'The 54 frequency columns do not change when a new delay is added; a new measurement row is created.',12)
    txt(fig,.065,.09,'Schematic timing (not to scale); ideal block-start separation used in the current code.\nNo decay or finite-width pulse response is included in this kernel.',10.5,color=MUT,linespacing=1.4)
    save_page(pdf, fig, png_dir, png_dpi)

    # Page 5: PSD discretization and a worked submatrix from actual selected rows.
    fig=page(5,'From a continuous spectrum to G = AP',
             'Each frequency bin contributes linearly to each measured correlation; the offset is an empirical nuisance term.')
    txt(fig,.065,.745,r'$G_j\simeq\gamma_e^2\int_0^\infty S_B(f)|Y_{m_j}(f)|^2\cos(2\pi fd_j)\,df$',20)
    txt(fig,.065,.656,r'$P_k=\gamma_e^2T^2\int_{\mathrm{bin}\ k}S_B(f)\,df,\qquad G_j\simeq\sum_{k=1}^{54} A_{jk}P_k+c$',19)
    txt(fig,.065,.593,'Approximate each bin by its center frequency. Example: three actual rows of Mask 5, two selected columns.',12.5,weight='bold')
    subset=np.array([7,28,42]); delays=subset+.2; freqs=np.array([32.8,41.]);h=filters(freqs)[4]; ds=delays+T+2*PI2
    sub=h*np.cos(2*np.pi*ds[:,None]*freqs[None,:]/1000)
    p=np.array([.10,.04]);c=.01;g=sub@p+c
    ax=fig.add_axes([.065,.27,.87,.26]);ax.axis('off')
    labels=['Global row','Storage Δ (µs)','Separation d (µs)','A: 32.8 kHz','A: 41.0 kHz','G (synthetic)']
    vals=[]
    for j,lag in enumerate(subset):
        row=119+LAGS[4].index(int(lag))
        vals.append([str(row),f'{delays[j]:.1f}',f'{ds[j]:.3f}',f'{sub[j,0]:+.4f}',f'{sub[j,1]:+.4f}',f'{g[j]:+.5f}'])
    tab=ax.table(cellText=vals,colLabels=labels,cellLoc='center',loc='center',bbox=[0,0,1,1]);tab.auto_set_font_size(False);tab.set_fontsize(12)
    for (r,k),cell in tab.get_celld().items():
        cell.set_edgecolor('#d7e1ea');cell.set_linewidth(.7);cell.set_facecolor(BG if r%2==0 else 'white')
        if r==0:cell.set_text_props(weight='bold',color=INK)
    txt(fig,.065,.222,rf'Example row {119+LAGS[4].index(42)}:  $G={sub[2,0]:.4f}(0.10)+{sub[2,1]:.4f}(0.04)+0.01={g[2]:+.5f}$',15)
    txt(fig,.065,.153,'P is shared by all rows for one NV. The example uses synthetic powers 0.10 and 0.04; all other bins are zero.',12)
    txt(fig,.065,.096,'c is a fitted constant residual offset, not a DC magnetic-noise bin. Noise and model error are omitted in this example.\nThe bin powers are phase-variance equivalents; an absolute magnetic PSD needs calibration and division by bin width.',10.8,color=MUT,linespacing=1.45)
    save_page(pdf, fig, png_dir, png_dpi)

def main(outdir, png_dpi=300, export_png=True):
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    path=outdir/'RQS_illustrated_analysis_guide_v2.pdf'
    if png_dpi <= 0:
        raise ValueError("png_dpi must be positive")
    png_dir = outdir / "RQS_illustrated_analysis_guide_v2_pages" if export_png else None
    if png_dir is not None:
        png_dir.mkdir(parents=True, exist_ok=True)
    with PdfPages(path,metadata={'Title':'Two-block RQS | Illustrated analysis guide'}) as pdf:
        fig=page(1,'From photon counts to correlation','One NV, one mask, one storage delay: four phase settings produce one G value.')
        ax=fig.add_axes([.07,.29,.44,.44]); names=['Ref A','Ref B','++','+−','−+','−−']; counts=[5,9,6.6,7.4,7.4,6.6]
        ax.bar(names,counts,color=['#8c9aa8','#8c9aa8',COL[0],COL[3],COL[3],COL[0]],width=.65);ax.set_ylabel('Mean photons per shot');ax.set_ylim(0,10.4);ax.axhline(7,ls='--',color=MUT,lw=1)
        for j,v in enumerate(counts):ax.text(j,v+.15,str(v),ha='center')
        txt(fig,.075,.22,'Synthetic photon counts (not measured data).',11,color=MUT)
        txt(fig,.55,.735,'Normalize each phase setting',15,weight='bold')
        txt(fig,.55,.66,r'$M_{ab}=\frac{2S_{ab}-A-B}{A-B}$',23)
        txt(fig,.55,.565,r'$M_{++}=\frac{2(6.6)-5-9}{5-9}=+0.20$',17)
        txt(fig,.55,.48,r'$(M_{++},M_{+-},M_{-+},M_{--})$',15)
        txt(fig,.55,.425,r'$=(+0.20,-0.20,-0.20,+0.20)$',17)
        txt(fig,.55,.32,r'$G=\frac{M_{++}-M_{+-}-M_{-+}+M_{--}}{4}$',20)
        txt(fig,.55,.245,r'$G=0.20$',23,weight='bold',color=COL[0])
        txt(fig,.07,.13,'Repeat for 128 mask-delay pairs → 128 G values per NV; 512 phase settings total.',15,weight='bold')
        txt(fig,.07,.086,'Ideal references A and B correspond to the two spin populations; the calibrated sign must be checked.',10,color=MUT)
        save_page(pdf, fig, png_dir, png_dpi)

        fig=page(2,'What the masks do','Each π pulse reverses the sign of phase accumulation; the Fourier response weights the magnetic frequencies.')
        a=fig.add_axes([.07,.22,.38,.52]); b=fig.add_axes([.54,.22,.39,.52]); fs=np.linspace(0,450,901);hs=filters(fs)
        for i,p in enumerate(MASKS):
            y0=2.8*(4-i);a.plot([0,p[0],p[0],p[1],p[1],6],y0+np.array([1,1,-1,-1,1,1])*.74,color=COL[i],lw=2)
            a.text(-.16,y0,f'M{i+1}',ha='right',va='center',color=COL[i],weight='bold')
            b.plot(fs,hs[i],color=COL[i],lw=1.7,label=f'M{i+1} ({len(LAGS[i])} delays)')
        a.set(xlim=(0,6),ylim=(-1.2,12.3),xlabel='Time within block (µs)',yticks=[],title='Actual pulse-center positions');a.grid(axis='x')
        b.plot(fs,np.average(hs,axis=0,weights=list(map(len,LAGS))),color=INK,lw=2.5,label='Delay-count weighted mean');b.axvline(33.3996,color=MUT,ls='--',lw=1);b.set(xlim=(0,450),ylim=(0,None),xlabel='Frequency (kHz)',ylabel='Normalized filter power',title='Complementary sensitivity');b.legend(fontsize=9,loc='upper right')
        txt(fig,.07,.11,r'$Y_m(f)=\int_0^T y_m(t)e^{i2\pi ft}\,dt$',17);txt(fig,.54,.11,r'$F_m(f)=|Y_m(f)/T|^2$',17)
        save_page(pdf, fig, png_dir, png_dpi)

        derivation_pages(pdf, png_dir, png_dpi)

        fig=page(6,'Why the second block adds frequency information','Two nearby frequencies have similar filter powers but different oscillations with storage delay.')
        ax=fig.add_axes([.075,.27,.58,.47]); lag=np.linspace(0,120,1001); f2=np.array([32.8,41.]); h=filters(f2)[4]; l=np.array(LAGS[4])+.2
        for k,f in enumerate(f2):
            ax.plot(lag,h[k]*np.cos(2*np.pi*f*(lag+T+2*PI2)/1000),color=COL[k*3],label=f'{f:g} kHz',lw=1.8)
            ax.scatter(l,h[k]*np.cos(2*np.pi*f*(l+T+2*PI2)/1000),color=COL[k*3],s=24,zorder=4)
        ax.axhline(0,color=MUT,lw=.8);ax.set(xlim=(0,120),xlabel='Storage delay Δ (µs)',ylabel='Response per unit spectral power',title='Mask 5: actual selected delays (dots)');ax.legend()
        txt(fig,.69,.72,'Compare two frequencies',14,weight='bold')
        txt(fig,.69,.66,r'$F_5(32.8\ \mathrm{kHz})=$'+f'{h[0]:.4f}',13)
        txt(fig,.69,.61,r'$F_5(41.0\ \mathrm{kHz})=$'+f'{h[1]:.4f}',13)
        d=42.2; vals=h*np.cos(2*np.pi*f2*(d+T+2*PI2)/1000)
        txt(fig,.69,.51,'At Δ = 42.2 µs:',13,weight='bold')
        txt(fig,.69,.45,f'32.8 kHz: {vals[0]:+.3f}\n41.0 kHz: {vals[1]:+.3f}',14,linespacing=1.5,va='top')
        txt(fig,.69,.31,'Opposite signs make the\nfrequencies distinguishable.',12,weight='bold',va='top')
        txt(fig,.075,.155,r'$A_{jk}=F_{m_j}(f_k)\cos(2\pi f_k d_j),\qquad d_j=T+\Delta_j+2t_{\pi/2}$',19)
        txt(fig,.075,.09,'Here tπ/2 = 44 ns. This formula uses identical masks in the two sensing blocks.',11,color=MUT)
        save_page(pdf, fig, png_dir, png_dpi)

        fig=page(7,'Build the actual sensitivity matrix','128 mask-delay rows × 54 frequency columns; each column is the signature of one frequency.')
        ax=fig.add_axes([.09,.19,.57,.57]); vmax=np.max(abs(A)); im=ax.imshow(A,aspect='auto',cmap='RdBu_r',norm=TwoSlopeNorm(vcenter=0,vmin=-vmax,vmax=vmax),extent=[F[0]-4.1,F[-1]+4.1,128.5,.5],interpolation='nearest');ax.set(xlabel='Frequency (kHz)',ylabel='Mask-delay row');ax.grid(False)
        start=0
        for i,l in enumerate(LAGS):
            ax.text(-7,start+(len(l)+1)/2,f'M{i+1}',ha='right',va='center',color=COL[i],weight='bold',clip_on=False)
            start+=len(l);ax.axhline(start+.5,color='white',lw=1)
        cb=fig.colorbar(im,cax=fig.add_axes([.675,.19,.015,.57]));cb.set_label('Signed response')
        txt(fig,.75,.735,'Model for one NV',14,weight='bold');txt(fig,.75,.67,r'$\mathbf{G}=\mathbf{A}\mathbf{P}+c\mathbf{1}$',18)
        txt(fig,.75,.59,'G: 128 measured correlations\nA: 128 mask-delay rows × 54 bins\nP: 54 unknown bin powers\nc: unknown constant offset',11.5,va='top',linespacing=1.7)
        txt(fig,.75,.35,'Actual ideal design',13,weight='bold');txt(fig,.75,.30,f'Rank after centering: {np.linalg.matrix_rank(Ac)}\nCondition number: {sv[0]/sv[-1]:.2f}\nGrid spacing: 8.2 kHz\nMaximum delay: 119.2 µs',11.5,va='top',linespacing=1.55)
        txt(fig,.09,.10,'A positive spectral power can produce either positive or negative G because A is signed.',12,weight='bold')
        save_page(pdf, fig, png_dir, png_dpi)

        fig=page(8,'Forward model versus inverse reconstruction','A known synthetic spectrum generates G; the solver tries to recover that spectrum from noisy G.')
        truth=np.zeros(len(F));truth[3]=.10;truth[4]=.04;truth[19]=.07;offset=.01
        clean=A@truth+offset;noise=.008; rng=np.random.default_rng(20261203);obs=clean+rng.normal(0,noise,len(clean)); est=fit(obs,.03);pred=X@est
        a=fig.add_axes([.08,.49,.39,.26]);b=fig.add_axes([.56,.49,.39,.26]);c=fig.add_axes([.08,.16,.87,.24])
        a.stem(F,truth,basefmt=' ',linefmt=COL[0],markerfmt='o');a.set(xlim=(0,450),ylim=(0,.12),xlabel='Frequency (kHz)',ylabel='Bin power',title='1. Synthetic input spectrum')
        b.plot(F,est[1:],'.-',color=COL[1],label='Reconstructed');b.stem(F,truth,basefmt=' ',linefmt='0.55',markerfmt='.',label='Input');b.set(xlim=(0,450),ylim=(0,.12),xlabel='Frequency (kHz)',ylabel='Bin power',title='3. Recovered spectrum');b.legend(fontsize=9)
        c.plot(np.arange(1,129),obs,'.',ms=4,color=MUT,label='2. Synthetic noisy G');c.plot(np.arange(1,129),pred,color=COL[1],lw=1.4,label='4. Predicted G from fit');c.plot(np.arange(1,129),clean,ls='--',lw=.9,color=COL[0],alpha=.7,label='Noise-free G');c.set(xlabel='Measurement row',ylabel='Correlation G');c.legend(ncol=3,fontsize=9,loc='upper right')
        txt(fig,.08,.075,f'Illustration only: independent Gaussian noise SD = {noise:.3f}, offset = {offset:.2f}, λ = 0.03. Noise level is not a measured SCC uncertainty.',10.5,color=MUT)
        save_page(pdf, fig, png_dir, png_dpi)

        fig=page(9,'Regularization and evidence of a real peak','Fit the measurements without interpreting every fluctuation as a spectral feature.')
        a=fig.add_axes([.075,.41,.53,.32]);
        for lam,col in [(0,COL[3]),(.03,COL[1]),(.3,COL[4])]:
            z=fit(obs,lam);a.plot(F,z[1:],'.-',ms=3,color=col,label=f'λ = {lam:g}')
        a.stem(F,truth,basefmt=' ',linefmt='0.6',markerfmt='.',label='Synthetic truth');a.set(xlim=(0,450),xlabel='Frequency (kHz)',ylabel='Bin power',title='Same noisy input, different smoothing');a.legend(fontsize=9,ncol=2)
        txt(fig,.075,.285,r'$\min_{\mathbf{P}\geq0,c}\ \|\mathbf{G}-\mathbf{A}\mathbf{P}-c\mathbf{1}\|^2+\lambda\|\mathbf{A}\|_2^2\|D_2\mathbf{P}\|^2$',17)
        txt(fig,.075,.23,'First term: fit measured correlations.\nSecond term: penalize curvature between adjacent frequency bins.',11.5,va='top',linespacing=1.5)
        txt(fig,.65,.73,'What to validate on real data',14,weight='bold')
        for j,(t,desc) in enumerate([('Reference contrast','Reject or flag unreliable NV readout.'),('Residuals','Look for systematic mask/delay structure.'),('Split-run reconstruction','Check repeatability with independent runs.'),('Held-out prediction','Compare against a constant-only model.'),('Physical controls','Check phase sign, pulse errors and decay.')]):
            y=.665-j*.101;txt(fig,.65,y,t,12,weight='bold',color=COL[0]);txt(fig,.65,y-.038,desc,10.7,color=MUT)
        txt(fig,.075,.10,'8.2 kHz is a reconstruction grid, not a demonstrated resolution. Strongly coupled nuclei may need a quantum model.',11,weight='bold')
        save_page(pdf, fig, png_dir, png_dpi)
    print(path, 'condition',sv[0]/sv[-1], 'rank',np.linalg.matrix_rank(Ac))
    if png_dir is not None:
        print(f'Exported {len(PAGE_NAMES)} PNG pages at {png_dpi} DPI: {png_dir}')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--outdir',type=Path,default=None)
    p.add_argument('--png-dpi',type=int,default=300,help='PNG export resolution (default: 300)')
    p.add_argument('--pdf-only',action='store_true',help='Skip individual PNG exports')
    args=p.parse_args()
    if args.outdir is None:
        try:
            from utils import data_manager as dm
            args.outdir=dm.get_output_folder(__file__)
        except ImportError:
            p.error('Specify --outdir outside Dioptric.')
    main(args.outdir, png_dpi=args.png_dpi, export_png=not args.pdf_only)
