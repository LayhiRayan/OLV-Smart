"""Bootstrap par groupe de doublons (intervalles a 95 %) sur les predictions de evaluation/stats/."""
import os,pickle,csv,json,sys
import numpy as np
from pathlib import Path
N=['peacock_spot','aculus','anthracnose','black_scale','psyllid','tuberculosis','olive_fly'];K=[0,2,3,4,5,6]
G={Path(r['file']).stem:r['group'] for r in csv.DictReader(open(os.environ.get('OLV_ROOT','D:/projet_olv')+'/data/merged_v1/manifest.csv'))}
HERE=Path(__file__).resolve().parent; S=HERE/'stats'; X=np.linspace(0,1,101)
def load(n):
    s=pickle.load(open(S/f'{n}.pkl','rb')); s=sorted(s,key=lambda d:d['im']); return s
def prep(s):
    names=[Path(d['im']).stem for d in s]
    o={}
    im=np.concatenate([np.full(len(d['conf']),i) for i,d in enumerate(s)]); cf=np.concatenate([d['conf'] for d in s]); pc=np.concatenate([d['pred_cls'] for d in s]).astype(int); tp=np.concatenate([d['tp'] for d in s if len(d['conf'])]).astype(float)
    for k in K:
        i=np.where(pc==k)[0]; i=i[np.argsort(-cf[i],kind='stable')]
        o[k]=(im[i],tp[i],cf[i],np.array([(d['target_cls']==k).sum() for d in s],float))
    return names,o
def ap(o,w,ious=(0,)):
    r=np.zeros((len(K),len(ious)))
    for a,k in enumerate(K):
        im,tp,cf,gt=o[k]; n=(gt*w).sum(); wi=w[im]
        if n==0: r[a]=np.nan; continue
        for b,j in enumerate(ious):
            t=np.cumsum(tp[:,j]*wi); f=np.cumsum((1-tp[:,j])*wi); rec=t/(n+1e-16); pr=t/np.maximum(t+f,1e-16)
            if len(rec)==0: continue
            mr=np.r_[0,rec,rec[-1],1]; mp=np.r_[1,pr,0,0]
            mp=np.maximum.accumulate(mp[::-1])[::-1]; r[a,b]=np.trapezoid(np.interp(X,mr,mp),X)
    return r
def f1(o,w,th):
    R=[]
    for a,k in enumerate(K):
        im,tp,cf,gt=o[k]; q=cf>=th[a]; wi=w[im]*q; T=(tp[:,0]*wi).sum(); P=wi.sum(); n=(gt*w).sum(); R.append((T/max(P,1e-9),T/max(n,1e-9),2*T/max(P+n,1e-9),T,P,n))
    return np.array(R)
def weights(names,B=2000,seed=0):
    g=np.array([G[n] for n in names]); u,inv=np.unique(g,return_inverse=True); rng=np.random.default_rng(seed)
    return [np.bincount(rng.integers(0,len(u),len(u)),minlength=len(u))[inv].astype(float) for _ in range(B)]
