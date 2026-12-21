from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from utils import kplotlib as kpl
from analysis.sc_rqs_work.sc_rqs_E1_review import OUT,METHODS,MODELS
kpl.init_kplotlib()
d=pd.read_csv(OUT/'contrasts.csv');r=pd.read_csv(OUT/'fit_and_cv_summary.csv');p=pd.read_csv(OUT/'predictions.csv')
colors=dict(Hahn='tab:blue',CPMG='tab:orange',RQS='tab:green')
names=dict(Hahn='Hahn echo',CPMG='CPMG',RQS='RQS')
models=dict(constant='Constant',real='Real independent',complex='Complex independent',paired_OFF_complex='Paired OFF complex')
out=OUT/'figures';out.mkdir(exist_ok=True)
def save(fig,stem):
 fig.tight_layout()
 for ext in ('pdf','png','svg'):
  fig.savefig(out/f'{stem}.{ext}',dpi=200,transparent=ext=='svg')
 plt.close(fig)
for tag in ('raw','thresholded'):
 a=d[(d.readout==tag)&(d.cohort=='frozen')];v=r[(r.readout==tag)&(r.cohort=='frozen')];pp=p[(p.readout==tag)&(p.cohort=='frozen')]
 for quantity,label in [('X','X contrast'),('Y','Y contrast'),('C','Coherence magnitude')]:
  fig,ax=plt.subplots()
  for method in METHODS:
   q=a[a.method==method].sort_values('duration_ns');t=q.duration_ns/1000
   for typ,ls in [('cal','--'),('off','-')]:
    y=np.hypot(q[typ+'_X'],q[typ+'_Y']) if quantity=='C' else q[typ+'_'+quantity]
    ax.plot(t,y,'o'+ls,color=colors[method],label=names[method]+' '+('cal.' if typ=='cal' else 'E1 OFF'))
  ax.set(xlabel='Sensing duration (us)',ylabel=label);ax.legend(fontsize=8,ncol=2);save(fig,tag+'_coherence_'+quantity)
 for basis in ('X','Y'):
  fig,ax=plt.subplots()
  for method in METHODS:
   q=a[a.method==method].sort_values('duration_ns');ax.plot(q.duration_ns/1000,q['on_'+basis]-q['off_'+basis],'o-',label=names[method],color=colors[method])
  ax.axhline(0,color='0.5',lw=.7);ax.set(xlabel='Sensing duration (us)',ylabel='ON - OFF '+basis+' contrast');ax.legend();save(fig,tag+'_RF_response_'+basis)
 for model in MODELS:
  fig,ax=plt.subplots()
  for method in METHODS:
   q=v[(v.method==method)&(v.model==model)].sort_values('freq_hz')
   ax.plot(q.freq_hz/1000,q.cv_rmse,'o-',label=names[method],color=colors[method])
  ax.set(xticks=[16.7,20],xlabel='Frequency hypothesis (kHz)',ylabel='Held-out RMSE');ax.legend();save(fig,tag+'_CV_'+model)
  for method in METHODS:
   q=pp[(pp.method==method)&(pp.model==model)]
   if model not in ('complex','paired_OFF_complex'):continue
   fig,ax=plt.subplots()
   for basis,marker in [('X','o'),('Y','s')]:
    for f,ls in [(16700,'-'),(20000,'--')]:
     qq=q[q.freq_hz==f].sort_values('duration_ns');t=qq.duration_ns/1000
     if f==16700:ax.plot(t,qq['d'+basis],marker,ls='none',label='Measured '+basis)
     ax.plot(t,qq['fit_'+basis],ls,label=f'{f/1000:g} kHz {basis}')
   ax.set(xlabel='Sensing duration (us)',ylabel='ON - OFF contrast');ax.legend(fontsize=7,ncol=2);save(fig,tag+'_'+method+'_'+model+'_fit')
print('Figures saved',len(list(out.glob('*.pdf'))),'PDF sets at',out)
