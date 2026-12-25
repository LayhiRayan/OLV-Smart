"""Figures de la phase d'amelioration (lancer apres les autres scripts). Sortie : evaluation/figures/"""
import os,csv,pickle
from pathlib import Path
import numpy as np, matplotlib as mpl; mpl.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent; U=os.environ.get('OLV_ROOT','D:/projet_olv')+'/'; O=HERE/'figures'; O.mkdir(exist_ok=True); W=3.45
mpl.rcParams.update({'font.size':8,'axes.titlesize':8,'font.family':'serif','axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.25,'legend.frameon':False})
def sv(f,n): f.savefig(O/f'{n}.pdf',bbox_inches='tight'); plt.close(f)
OR,BL,GR,GY='#d55e00','#0072b2','#009e73','#8a8a8a'
lab=['peacock spot','anthracnose','black scale','psyllid','tuberculosis','olive fly']
# forest
P,B=pickle.load(open(HERE/'boot_test.pkl','rb')); p,b=pickle.load(open(HERE/'boot_sl.pkl','rb'))
f,a=plt.subplots(figsize=(W,2.75)); y=np.arange(8)[::-1]
for j,(m,c,l) in enumerate((('ex42',BL,'seed 42'),('ex7',GR,'seed 7'))):
    d=P[m+'_test_960']-P['far_test_960']; e=B[m+'_test_960']-B['far_test_960']
    pt=np.r_[d,d.mean(),d[:5].mean()]; S=np.c_[e,np.nanmean(e,1),e[:,:5].mean(1)]; lo,hi=np.nanpercentile(S,[2.5,97.5],axis=0)
    a.errorbar(100*pt,y+.14-.28*j,xerr=100*np.array([pt-lo,hi-pt]),fmt='o' if j==0 else 's',ms=3.5,color=c,lw=1.1,capsize=2,label=l)
a.axvline(0,color='k',lw=.7); a.axhline(1.5,color='#bbb',lw=.6); a.set_yticks(y); a.set_yticklabels(lab+['mean, 6 classes','mean without fly']); a.grid(axis='y',alpha=0); a.set_xlabel('change in test AP@0.5 (points)'); a.legend(fontsize=7,loc='upper right'); sv(f,'forest')
# curves
def rd(q): return [{k.strip():float(v) for k,v in r.items()} for r in csv.DictReader(open(U+f'runs/ft/{q}/results.csv'))]
f,ax=plt.subplots(1,2,figsize=(W,1.75))
for q,c,l in(('ft_far_aug_v3',OR,'free rotation'),('ft_far_exact',BL,'exact, seed 42'),('ft_far_exact_s7',GR,'exact, seed 7')):
    R=rd(q)
    for a,k in zip(ax,('metrics/mAP50(B)','metrics/mAP50-95(B)')): a.plot([r['epoch'] for r in R],[r[k] for r in R],color=c,lw=1,label=l)
for a,v,t in zip(ax,(.649,.514),('mAP@0.5','mAP@0.5:0.95')): a.axhline(v,color='k',ls='--',lw=.9,label='before'); a.set_title(t); a.set_xlabel('epoch'); a.tick_params(labelsize=7)
f.tight_layout(w_pad=.6); h,l=ax[0].get_legend_handles_labels(); f.legend(h,l,ncol=2,fontsize=7,loc='upper center',bbox_to_anchor=(.5,1.17)); sv(f,'curves')
# confusion after only
L=['peacock','anthrac.','b. scale','psyllid','tubercul.','fly','none']; ix=[0,2,3,4,5,6,7]
f,a=plt.subplots(figsize=(W,2.5)); q=np.load(HERE/'cm_ex42.npy'); q=(q/np.maximum(q.sum(0),1))[np.ix_(ix,ix)]; a.imshow(q,cmap='Blues',vmin=0,vmax=1,aspect='auto'); a.grid(False)
for i in range(7):
    for j in range(7):
        if q[i,j]>.004: a.text(j,i,f'{q[i,j]:.2f}',ha='center',va='center',fontsize=7,color='w' if q[i,j]>.55 else 'k')
a.set_xticks(range(7)); a.set_yticks(range(7)); a.set_xticklabels(L,fontsize=6.5); a.set_yticklabels(L,fontsize=7); a.set_ylabel('predicted class'); a.set_xlabel('true class'); sv(f,'confusion')
# tradeoff
f,ax=plt.subplots(1,3,figsize=(W,1.75)); x=np.arange(3); cl=[GY,BL,GR]; nm=['before','ft-42','ft-7']
for a,v,t,yl in zip(ax,([.477,.518,.531],[.466,.424,.431],[63,43,43]),('close-up','35 % scale','video'),('mAP@0.5','mAP@0.5','tracks')):
    a.bar(x,v,.68,color=cl); a.set_xticks(x); a.set_xticklabels(nm,rotation=40,ha='right',fontsize=7); a.set_title(t); a.set_ylabel(yl,fontsize=7,labelpad=1); a.tick_params(axis='y',labelsize=6.5)
    for i,q in enumerate(v): a.text(i,q*.97,f'{q:.2f}' if q<1 else q,ha='center',va='top',fontsize=6.5,color='w')
    a.set_ylim(0,max(v)*1.16)
ax[2].axhline(68,color='k',ls='--',lw=.8); ax[2].set_ylim(0,79); ax[2].text(2.45,69,'annotated',fontsize=6,ha='right',va='bottom')
f.tight_layout(w_pad=.4); sv(f,'tradeoff')
