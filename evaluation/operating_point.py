"""Precision, rappel, F1 a 0.25 et seuils par classe regles sur la validation."""
from bootstrap import *
grid=np.arange(.05,.80,.05); R={}
ci=lambda x:np.nanpercentile(x,[2.5,97.5]).round(3)
out={}
for m in('far','ex42','ex7'):
    for t in('','_tta'):
        nv,v=prep(load(f'SL_{m}_val_960{t}')); nt,o=prep(load(f'SL_{m}_test_960{t}')); ov=np.ones(len(nv)); ot=np.ones(len(nt))
        F=np.array([f1(v,ov,[g]*6)[:,2] for g in grid]); th=grid[F.argmax(0)]
        Ws=weights(nt,1000)
        for lab,h in(('0.25',np.full(6,.25)),('tuned',th),('0.35',np.full(6,.35))):
            r=f1(o,ot,h); b=np.array([f1(o,w,h)[:,2].mean() for w in Ws]); out[m+t,lab]=(r,b)
            print(m+t,lab,'F1',r[:,2].mean().round(3),ci(b),'P',r[:,0].mean().round(3),'R',r[:,1].mean().round(3),'micro',(r[:,3].sum()/r[:,4].sum()).round(3),(r[:,3].sum()/r[:,5].sum()).round(3),'th',h.round(2) if lab=='tuned' else ''); 
            if lab!='0.35' : print('   P',r[:,0].round(3),'R',r[:,1].round(3),'F',r[:,2].round(3))
def d(a,b): x=out[a][1]-out[b][1]; print(a,'-',b,(out[a][0][:,2].mean()-out[b][0][:,2].mean()).round(3),ci(x),(x<=0).mean())
d(('ex42','0.25'),('far','0.25'));d(('ex7','0.25'),('far','0.25'));d(('ex42_tta','0.25'),('ex42','0.25'));d(('ex7_tta','0.25'),('ex7','0.25'))
for m in('far','ex42','ex7','ex42_tta','ex7_tta','far_tta'): d((m,'tuned'),(m,'0.25'))
