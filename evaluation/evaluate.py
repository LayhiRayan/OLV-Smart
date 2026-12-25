"""Evaluation des detecteurs sur les vraies boites et sur la vue lointaine (images a 35 %).
Les predictions sont enregistrees dans evaluation/stats/ puis lues par les scripts bootstrap.
Variables : OLV_ROOT (defaut D:/projet_olv), OLV_DEVICE (defaut 0 ; mettre cpu sans carte graphique)."""
import shutil,sys,os,csv,random,pickle,time
from pathlib import Path
import cv2,numpy as np
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionValidator
HERE=Path(__file__).resolve().parent
U=os.environ.get('OLV_ROOT','D:/projet_olv').rstrip('/\\')+'/'; DEV=os.environ.get('OLV_DEVICE','0')
B=HERE/'ev'; OUT=HERE/'stats'; OUT.mkdir(exist_ok=True)
W={'y11n':'cmp_yolo11n','y11s':'yolo11s_v1','far':'yolo11n_loin','free':'ft/ft_far_aug_v3','ex42':'ft/ft_far_exact','ex7':'ft/ft_far_exact_s7'}
W={k:f'{U}runs/{v}/weights/best.pt' for k,v in W.items()}
N=['peacock_spot','aculus','anthracnose','black_scale','psyllid','tuberculosis','olive_fly']
M=list(csv.DictReader(open(U+'data/merged_v1/manifest.csv')))
def prepare(split):     # copie les images a vraies boites de merged_v1
    d=B/split
    if d.exists(): return
    (d/'images').mkdir(parents=True);(d/'labels').mkdir()
    for r in M:
        if r['split']!=split or r['source'] not in('prof_arina','tfg'): continue
        src=Path(U)/'data/merged_v1'; l=Path(r['file']).stem+'.txt'
        shutil.copy2(src/'images'/split/r['file'],d/'images'/r['file'])
        if (src/'labels'/split/l).exists(): shutil.copy2(src/'labels'/split/l,d/'labels'/l)
def far(split,S=.35,n=640):     # identical to scripts/eval_loin.py
    d=B/f'{split}35'
    if d.exists(): return
    (d/'images').mkdir(parents=True);(d/'labels').mkdir()
    rng=random.Random(0)
    for r in M:
        if r['split']!=split or r['source'] not in('prof_arina','tfg'): continue
        f=r['file'];im=cv2.imread(str(B/split/'images'/f))
        if im is None: print('missing',f);continue
        h,w=im.shape[:2];lab=B/split/'labels'/(Path(f).stem+'.txt')
        L=[l.split()[:5] for l in lab.read_text().strip().splitlines()] if lab.exists() else []
        sc=S*n/max(h,w);nh,nw=max(8,int(h*sc)),max(8,int(w*sc))
        c=np.full((n,n,3),114,np.uint8);x0,y0=rng.randint(0,n-nw),rng.randint(0,n-nh)
        c[y0:y0+nh,x0:x0+nw]=cv2.resize(im,(nw,nh),interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(d/'images'/(Path(f).stem+'.jpg')),c)
        (d/'labels'/(Path(f).stem+'.txt')).write_text('\n'.join(f"{k} {(x0+float(a)*nw)/n:.6f} {(y0+float(b)*nh)/n:.6f} {float(q)*nw/n:.6f} {float(z)*nh/n:.6f}" for k,a,b,q,z in L))
class V(DetectionValidator):
    S=None
    def init_metrics(s,m):
        super().init_metrics(m); V.S=[]; o=s.metrics.update_stats
        def u(st): V.S.append({k:np.array(st[k]) for k in('tp','conf','pred_cls','target_cls')}|{'im':st['im_name']}); return o(st)
        s.metrics.update_stats=u
def go(m,ds,sz,aug=False):
    p=OUT/f"{m}_{ds}_{sz}{'_tta' if aug else ''}.pkl"
    if p.exists(): return
    y=B/f'{ds}.yaml'; y.write_text(f"path: {B/ds}\ntrain: images\nval: images\nnames: {N}\n")
    t=time.time(); r=YOLO(W[m]).val(validator=V,data=str(y),imgsz=sz,batch=8,device=DEV,workers=0,plots=False,verbose=False,augment=aug)
    pickle.dump(V.S,open(p,'wb'))
    print(p.stem,round(r.box.map50,4),round(r.box.map,4),dict(zip([N[i][:5] for i in r.box.ap_class_index],r.box.ap50.round(3).tolist())),len(V.S),round(time.time()-t),'s',flush=True)
if __name__=='__main__':
    for s in('test','val'): prepare(s); far(s)
    for m in('far','ex42','ex7','y11n','y11s','free'):
        go(m,'test',960)
        go(m,'test',640)
    for m in('far','ex42','ex7','y11n','y11s'): go(m,'test',960,True)
    for m in('y11n','far','ex42','ex7','free'): go(m,'val35',960)
    for m in('y11n','far','ex42','ex7','free'): go(m,'test35',960)
    for m in('far','ex42','ex7'): go(m,'val',960); go(m,'val',960,True)
