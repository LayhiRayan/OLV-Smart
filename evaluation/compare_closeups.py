"""Gros plans : mAP@0.5, ecarts entre modeles et effet du TTA."""
from bootstrap import *
D={}
for n in ['far_test_960','ex42_test_960','ex7_test_960','free_test_960','y11n_test_960','y11s_test_960','y11n_test_640','y11s_test_640','far_test_640','far_test_960_tta','ex42_test_960_tta','ex7_test_960_tta','y11n_test_960_tta']:
    nm,o=prep(load(n)); D[n]=(nm,o)
base=D['far_test_960'][0]
assert all(v[0]==base for v in D.values())
one=np.ones(len(base)); Ws=weights(base)
P={n:ap(o,one)[:,0] for n,(_,o) in D.items()}
B={n:np.array([ap(o,w)[:,0] for w in Ws]) for n,(_,o) in D.items()}
pickle.dump((P,B),open(HERE/'boot_test.pkl','wb'))
ci=lambda x:np.nanpercentile(x,[2.5,97.5]).round(3)
for n in D: print(n,P[n].mean().round(4),ci(np.nanmean(B[n],1)),P[n].round(3))
def diff(a,b):
    d=np.nanmean(a[1],1)-np.nanmean(b[1],1); five=np.nanmean(a[1][:,:5],1)-np.nanmean(b[1][:,:5],1)
    return round(a[0].mean()-b[0].mean(),4),ci(d),'P(<=0)=%.3f'%(d<=0).mean(),'| w/o fly',round(a[0][:5].mean()-b[0][:5].mean(),4),ci(five),'| per class',[(N[k][:5],round(a[0][i]-b[0][i],3),*ci(a[1][:,i]-b[1][:,i])) for i,k in enumerate(K)]
g=lambda n:(P[n],B[n]); mean=lambda a,b:((P[a]+P[b])/2,(B[a]+B[b])/2)
ex=mean('ex42_test_960','ex7_test_960'); ext=mean('ex42_test_960_tta','ex7_test_960_tta')
for t,a,b in [('ex42-far',g('ex42_test_960'),g('far_test_960')),('ex7-far',g('ex7_test_960'),g('far_test_960')),('exmean-far',ex,g('far_test_960')),('ex42-free',g('ex42_test_960'),g('free_test_960')),('free-far',g('free_test_960'),g('far_test_960')),('TTA far',g('far_test_960_tta'),g('far_test_960')),('TTA ex42',g('ex42_test_960_tta'),g('ex42_test_960')),('TTA ex7',g('ex7_test_960_tta'),g('ex7_test_960')),('ex42tta-far',g('ex42_test_960_tta'),g('far_test_960')),('ex42tta-fartta',g('ex42_test_960_tta'),g('far_test_960_tta')),('ex42-y11n640',g('ex42_test_960'),g('y11n_test_640')),('ex42-ex7',g('ex42_test_960'),g('ex7_test_960')),('y11n-y11s 640',g('y11n_test_640'),g('y11s_test_640'))]: print(t,*diff(a,b))
