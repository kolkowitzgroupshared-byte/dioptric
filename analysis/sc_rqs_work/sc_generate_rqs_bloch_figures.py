"""Generate vector PDF Bloch-sphere diagrams for single- and two-block RQS.

Usage:
    python generate_rqs_bloch_figures.py --outdir /path/to/output
    python generate_rqs_bloch_figures.py --outdir "G:\\nvdata\\pc_Purcell\\branch_master\\sc_rqs_bloch_figures\\2026_12" --png

Without --outdir, use Dioptric's data_manager if available; otherwise require
an explicit output directory. No hardware access. Requires numpy, matplotlib.
Ideal active right-handed rotations, even number of X pi pulses per block,
complete transverse dephasing during two-block storage, no T1 relaxation.
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.backends.backend_pdf import PdfPages

plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.family': 'DejaVu Sans'})
BLUE, ORANGE = '#1f77b4', '#e68523'
az, el = np.deg2rad([43, 23])
PROJ = np.array([[np.cos(az), -np.sin(az), 0],
                 [-np.sin(el)*np.sin(az), -np.sin(el)*np.cos(az), np.cos(el)]])
THETA = np.linspace(0, 2*np.pi, 250)

def rx(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[1,0,0],[0,c,-s],[0,s,c]])

def ry(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]])

def rz(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c,-s,0],[s,c,0],[0,0,1]])

def sphere(ax, v, formula, label, component=None, last=False):
    ax.set_aspect('equal'); ax.set(xlim=(-1.36,1.36), ylim=(-1.88,1.32)); ax.axis('off')
    ax.add_patch(Circle((0,0),1,fill=False,edgecolor='0.55',lw=1))
    for k,l in [(0,1),(0,2),(1,2)]:
        xyz=np.zeros((3,len(THETA))); xyz[k]=np.cos(THETA); xyz[l]=np.sin(THETA)
        ax.plot(*(PROJ@xyz),':',lw=.7,color='0.73')
    for k,name in enumerate('xyz'):
        vec=PROJ[:,k]
        ax.annotate('',xy=1.08*vec,xytext=-vec,arrowprops=dict(arrowstyle='->',lw=.8,color='0.55'))
        ax.text(*(vec*1.20),name,ha='center',va='center',fontsize=10,color='0.3')
    end=PROJ@np.asarray(v)
    ax.annotate('',xy=end,xytext=(0,0),arrowprops=dict(arrowstyle='-|>',lw=2.7,mutation_scale=17,color=BLUE))
    if component is not None:
        p=np.zeros(3); p[component]=v[component]; ep=PROJ@p
        ax.plot([end[0],ep[0]],[end[1],ep[1]],'--',lw=1,color=ORANGE)
        ax.annotate('',xy=ep,xytext=(0,0),arrowprops=dict(arrowstyle='-|>',lw=2,mutation_scale=12,color=ORANGE))
    ax.text(0,-1.30,formula,ha='center',va='center',fontsize=13)
    ax.text(0,-1.65,label,ha='center',va='center',fontsize=12.4,
            color='#184e78' if last else ORANGE if component is not None else '0.2',
            fontweight='bold' if last else 'normal')

def connect(ax):
    ax.annotate('',xy=(1.53,0),xytext=(1.23,0),arrowprops=dict(arrowstyle='->',lw=1,color='0.5'),annotation_clip=False)

def row_label(ax,label):
    ax.text(-1.42,.20,label,ha='right',va='center',fontsize=17,fontweight='bold',clip_on=False)

def sign(x): return '+' if x>0 else '-'

def single_block(phi):
    c,s=np.cos(phi),np.sin(phi)
    fig,axes=plt.subplots(2,4,figsize=(15.5,9))
    headers=['Initialize\n$|0\\rangle$','Preparation\n$R_y(+\\pi/2)$',
             'Sensing block\n$R_z(\\phi)$','Readout pulse\n$R_y(-a\\pi/2)$']
    for j,h in enumerate(headers): axes[0,j].set_title(h,fontsize=14,fontweight='bold',pad=12)
    for i,a in enumerate([1,-1]):
        v0=np.array([0.,0.,1.]); v1=ry(np.pi/2)@v0; v2=rz(phi)@v1; v3=ry(-a*np.pi/2)@v2
        assert np.allclose(v3,[0,s,a*c])
        fs=[r'$(0,0,1)$',r'$(1,0,0)$',r'$(c,s,0)$',rf'$(0,s,{sign(a)}c)$']
        ls=[r'$z=1$',r'$x=1$',rf'$x=\cos\phi={c:.3f}$',rf'$M_{{{sign(a)}}}={sign(a)}\cos\phi={a*c:+.3f}$']
        for j,(ax,v,f,l) in enumerate(zip(axes[i],[v0,v1,v2,v3],fs,ls)):
            sphere(ax,v,f,l,{2:0,3:2}.get(j),j==3)
            if j==0: row_label(ax,f'({sign(a)})')
            if j<3: connect(ax)
    fig.suptitle('Single-block RQS: Bloch-sphere evolution and phase variance',fontsize=22,fontweight='bold',y=.985)
    fig.text(.52,.936,rf'$(x,y,z)$ = Bloch vector; $c=\cos\phi,\ s=\sin\phi$; example: $\phi={np.rad2deg(phi):g}^\circ$; $a=\pm1$ labels the readout phase.',ha='center',fontsize=13)
    fig.subplots_adjust(left=.075,right=.985,top=.845,bottom=.30,hspace=.13,wspace=.035)
    fig.add_artist(plt.Line2D([.065,.985],[.287,.287],transform=fig.transFigure,color='0.8',lw=1))
    fig.text(.067,.260,'HOW THE PHASE VARIANCE APPEARS',fontsize=13,fontweight='bold',color='#184e78')
    fig.text(.067,.218,r'$x=\cos\phi\quad\longrightarrow\quad z=a\cos\phi\quad\longrightarrow\quad M_a=a\langle\cos\phi\rangle,\qquad C=\frac{M_+-M_-}{2}=\langle\cos\phi\rangle$',fontsize=16)
    fig.text(.067,.163,r'$\cos\phi=1-\frac{\phi^2}{2}+\cdots\qquad\Longrightarrow\qquad 2(1-C)\simeq\langle\phi^2\rangle=\mathrm{Var}(\phi)\quad\mathrm{if}\ \langle\phi\rangle=0$',fontsize=16)
    fig.text(.067,.114,rf'Fixed-phase example: $C={c:.4f},\quad 2(1-C)={2*(1-c):.4f},\quad \phi^2={phi**2:.4f}$ rad$^2$.',fontsize=13)
    fig.text(.067,.074,r'Comparison: single block $\longrightarrow\langle\phi^2\rangle$; two blocks $\longrightarrow\langle\phi_1\phi_2\rangle$ (weak-phase limit).',fontsize=14,fontweight='bold',color='#184e78')
    fig.text(.067,.026,'Ideal even-parity sensing block shown as its net Z rotation. Blue: full Bloch vector; orange: measured projection.\nIllustrative complementary readout phases; calibrated population contrast and negligible control/coherence losses assumed.',fontsize=10.7,color='0.3')
    return fig

def two_block(phi1,phi2):
    c1,s1=np.cos(phi1),np.sin(phi1); c2,s2=np.cos(phi2),np.sin(phi2)
    fig,axes=plt.subplots(4,8,figsize=(23,13.6))
    headers=['Initialize\n$|0\\rangle$','Preparation\n$R_y(+\\pi/2)$','Sensing block 1\n$R_z(\\phi_1)$','Storage pulse\n$R_x(a\\pi/2)$','Storage delay\n$\\Delta$','Retrieval pulse\n$R_x(b\\pi/2)$','Sensing block 2\n$R_z(\\phi_2)$','Readout pulse\n$R_y(-\\pi/2)$']
    for j,h in enumerate(headers): axes[0,j].set_title(h,fontsize=14,fontweight='bold',pad=15)
    for i,(a,b) in enumerate([(1,1),(1,-1),(-1,1),(-1,-1)]):
        q=a*b; sa=sign(a); sq=sign(q); sm=sign(-q)
        v0=np.array([0.,0.,1.]); v1=ry(np.pi/2)@v0; v2=rz(phi1)@v1
        v3=rx(a*np.pi/2)@v2; v4=v3*np.array([0,0,1]); v5=rx(b*np.pi/2)@v4
        v6=rz(phi2)@v5; v7=ry(-np.pi/2)@v6
        assert np.allclose(v7,[0,-q*s1*c2,q*s1*s2])
        fs=[r'$(0,0,1)$',r'$(1,0,0)$',r'$(c_1,s_1,0)$',rf'$(c_1,0,{sa}s_1)$',rf'$(0,0,{sa}s_1)$',rf'$(0,{sm}s_1,0)$',rf'$({sq}s_1s_2,{sm}s_1c_2,0)$',rf'$(0,{sm}s_1c_2,{sq}s_1s_2)$']
        ls=[r'$z=1$',r'$x=1$',rf'$y=s_1={s1:.2f}$',rf'$z={sa}s_1={a*s1:+.2f}$',rf'$z={sa}s_1={a*s1:+.2f}$',rf'$y={sm}s_1={-q*s1:+.2f}$',rf'$x={sq}s_1s_2={q*s1*s2:+.2f}$',rf'$M_{{{sa}{sign(b)}}}={sq}s_1s_2={q*s1*s2:+.2f}$']
        for j,(ax,v,f,l) in enumerate(zip(axes[i],[v0,v1,v2,v3,v4,v5,v6,v7],fs,ls)):
            sphere(ax,v,f,l,{2:1,3:2,6:0,7:2}.get(j),j==7)
            if j==0: row_label(ax,f'({sa}{sign(b)})')
            if j<7: connect(ax)
    fig.suptitle('Complete two-block RQS: Bloch-sphere evolution and phase-cycled correlation',fontsize=24,fontweight='bold',y=.987)
    fig.text(.52,.951,rf'$(x,y,z)$ = Bloch vector; $s_i=\sin\phi_i,\quad c_i=\cos\phi_i$; example: $\phi_1={np.rad2deg(phi1):g}^\circ,\ \phi_2={np.rad2deg(phi2):g}^\circ$',ha='center',fontsize=15)
    fig.subplots_adjust(left=.067,right=.987,top=.89,bottom=.225,hspace=.075,wspace=.025)
    fig.add_artist(plt.Line2D([.065,.985],[.214,.214],transform=fig.transFigure,color='0.8',lw=1))
    fig.text(.067,.189,'HOW THE PHASE PRODUCT APPEARS',fontsize=13,fontweight='bold',color='#184e78')
    fig.text(.067,.153,r'$z_{\mathrm{store}}=a\sin\phi_1\quad\longrightarrow\quad y_{\mathrm{retrieve}}=-ab\sin\phi_1\quad\longrightarrow\quad x_{\mathrm{block\,2}}=-y_{\mathrm{retrieve}}\sin\phi_2=ab\sin\phi_1\sin\phi_2\quad\longrightarrow\quad M_{ab}=ab\sin\phi_1\sin\phi_2$',fontsize=17)
    fig.text(.067,.119,r'$M_{++}=M_{--}=+\sin\phi_1\sin\phi_2,\qquad M_{+-}=M_{-+}=-\sin\phi_1\sin\phi_2$     (isolated correlation contributions for fixed phases)',fontsize=16)
    fig.text(.067,.076,r'$G=\frac{M_{++}-M_{+-}-M_{-+}+M_{--}}{4}=\frac{1}{4}\sum_{a,b=\pm1}abM_{ab}=\langle\sin\phi_1\sin\phi_2\rangle\simeq\langle\phi_1\phi_2\rangle$     (averaged over shots; small phases in radians)',fontsize=17)
    fig.text(.067,.035,f'Illustrated ideal fixed-phase example: G = {s1*s2:.4f}. Blue = full Bloch vector; orange = selected component. Both sensing blocks contain two X pi pulses, represented by their net Z rotations.',fontsize=11.8)
    fig.text(.067,.016,'Storage illustration assumes complete transverse dephasing and negligible T1 relaxation. Four-phase subtraction also rejects common surviving transverse contributions for ideal control.',fontsize=11.8,color='0.3')
    return fig

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--outdir',type=Path,default=None)
    p.add_argument('--phi1-deg',type=float,default=30.,help='First phase; also used for single-block plot')
    p.add_argument('--phi2-deg',type=float,default=30.)
    p.add_argument('--png',action='store_true',help='Also save high-resolution PNGs')
    args=p.parse_args()
    out=args.outdir
    if out is None:
        try:
            from utils import data_manager as dm
            out=dm.get_output_folder(__file__)
        except ImportError:
            p.error('Specify --outdir (outside Dioptric, no default output path).')
    out=Path(out).resolve(); out.mkdir(parents=True,exist_ok=True)
    a,b=np.deg2rad([args.phi1_deg,args.phi2_deg])
    figures=[('RQS_single_block_bloch_evolution',single_block(a)),('RQS_two_block_bloch_evolution',two_block(a,b))]
    with PdfPages(out/'RQS_bloch_comparison.pdf') as combined:
        for name,fig in figures:
            fig.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.2)
            combined.savefig(fig,bbox_inches='tight',pad_inches=.2)
            if args.png: fig.savefig(out/(name+'.png'),dpi=220,bbox_inches='tight',pad_inches=.2)
            plt.close(fig)
            print('Saved:',out/(name+'.pdf'))
    print('Saved:',out/'RQS_bloch_comparison.pdf')

if __name__=='__main__': main()
