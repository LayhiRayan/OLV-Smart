"""mAP@0.5:0.95 et AP avec une seule classe par boite."""
from bootstrap import *
I=tuple(range(10)); ci=lambda x:np.nanpercentile(x,[2.5,97.5]).round(3)
D={m:prep(load(f'{m}_test_960')) for m in('far','free','ex42','ex7')}; nm=D['far'][0]; Ws=weights(nm,1000); one=np.ones(len(nm))
P={m:ap(o,one,I).mean() for m,(_,o) in D.items()}; B={m:np.array([np.nanmean(ap(o,w,I)) for w in Ws]) for m,(_,o) in D.items()}
for m in P: print(m,P[m].round(4),ci(B[m]))
for a,b in(('free','far'),('ex42','free'),('ex7','free'),('ex42','far'),('ex7','far')): print(a,b,(P[a]-P[b]).round(4),ci(B[a]-B[b]))
S={m:prep(load(f'SL_{m}_test_960')) for m in('far','ex42','ex7')}; Ws=weights(nm,2000)
p={m:ap(o,one)[:,0] for m,(_,o) in S.items()}; b={m:np.array([ap(o,w)[:,0] for w in Ws]) for m,(_,o) in S.items()}
for m in p: print('SL',m,p[m].mean().round(4),ci(np.nanmean(b[m],1)),p[m].round(3))
for m in('ex42','ex7'):
    print('SL',m,'-far',(p[m]-p['far']).mean().round(4),ci(np.nanmean(b[m]-b['far'],1)),'5cls',(p[m]-p['far'])[:5].mean().round(4),ci((b[m]-b['far'])[:,:5].mean(1)))
    for i,k in enumerate(K): print('  ',N[k],(p[m]-p['far'])[i].round(3),ci(b[m][:,i]-b['far'][:,i]))
pickle.dump((p,b),open(HERE/'boot_sl.pkl','wb'))
