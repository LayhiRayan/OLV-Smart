"""Vue lointaine (35 %) et validation."""
from bootstrap import *
D={n:prep(load(n)) for n in['y11n_test35_960','far_test35_960','ex42_test35_960','ex7_test35_960','free_test35_960','far_val_960','far_val_960_tta','ex42_val_960','ex42_val_960_tta','ex7_val_960','ex7_val_960_tta','y11n_val35_960','far_val35_960','ex42_val35_960','ex7_val35_960']}
ci=lambda x:np.nanpercentile(x,[2.5,97.5]).round(3); P={};B={}
for n,(nm,o) in D.items():
    Ws=weights(nm,1000); P[n]=ap(o,np.ones(len(nm)))[:,0]; B[n]=np.nanmean(np.array([ap(o,w)[:,0] for w in Ws]),1); print(n,P[n].mean().round(4),ci(B[n]))
def d(a,b): x=B[a]-B[b]; print(a,'-',b,(P[a].mean()-P[b].mean()).round(4),ci(x),(x>=0).mean())
for s in('val35','test35'):
    for m in('ex42','ex7','y11n')+(('free',) if s=='test35' else ()): d(f'{m}_{s}_960',f'far_{s}_960')
for m in('far','ex42','ex7'): d(f'{m}_val_960_tta',f'{m}_val_960')
for m in('ex42','ex7'): d(f'{m}_val_960','far_val_960')
