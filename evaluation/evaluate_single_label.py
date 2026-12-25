"""Meme evaluation avec une seule classe par boite (comme en utilisation reelle) + matrices de confusion."""
import sys,time,pickle
from evaluate import *
from ultralytics.utils import nms
import ultralytics.models.yolo.detect.val as VV
_o=nms.non_max_suppression
def one(*a,**k): k['multi_label']=False; return _o(*a,**k)
nms.non_max_suppression=one
if hasattr(VV,'nms'): VV.nms.non_max_suppression=one
import evaluate
def go1(m,ds,aug):
    p=OUT/f"SL_{m}_{ds}_960{'_tta' if aug else ''}.pkl"
    if p.exists(): return
    y=B/f'{ds}.yaml'; y.write_text(f"path: {B/ds}\ntrain: images\nval: images\nnames: {N}\n"); r=YOLO(W[m]).val(validator=V,data=str(y),imgsz=960,batch=8,device=DEV,workers=0,plots=False,verbose=False,augment=aug)
    pickle.dump(V.S,open(p,'wb')); print(p.stem,round(r.box.map50,4),dict(zip([N[i][:5] for i in r.box.ap_class_index],r.box.ap50.round(3).tolist())),flush=True)
def cm(m):
    from ultralytics.utils.metrics import ConfusionMatrix
    import torch
    M7=np.zeros((8,8))
    for f in sorted((B/'test'/'images').glob('*')):
        im=cv2.imread(str(f));h,w=im.shape[:2]
        r=mods.setdefault(m,YOLO(W[m])).predict(im,imgsz=960,conf=.25,iou=.7,device=DEV,verbose=False)[0]
        g=np.loadtxt(B/'test'/'labels'/(f.stem+'.txt'),ndmin=2) if (B/'test'/'labels'/(f.stem+'.txt')).stat().st_size else np.zeros((0,5))
        gb=np.c_[(g[:,1]-g[:,3]/2)*w,(g[:,2]-g[:,4]/2)*h,(g[:,1]+g[:,3]/2)*w,(g[:,2]+g[:,4]/2)*h]
        c=ConfusionMatrix(names={i:n for i,n in enumerate(N)}); c.process_batch({'cls':r.boxes.cls,'conf':r.boxes.conf,'bboxes':r.boxes.xyxy},{'cls':torch.tensor(g[:,0]),'bboxes':torch.tensor(gb).float()},conf=.25,iou_thres=.5); M7+=c.matrix
    np.save(HERE/f'cm_{m}.npy',M7); print('CM',m,(M7/np.maximum(M7.sum(0),1)).round(2).tolist(),flush=True)
mods={}
go1('far','test',False)
go1('ex42','test',False); cm('far'); cm('ex42')
for m in('far','ex42','ex7'):
    for ds in('test','val'):
        for a in(False,True): go1(m,ds,a)
