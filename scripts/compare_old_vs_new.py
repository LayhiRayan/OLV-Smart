import csv, collections, numpy as np
from ultralytics import YOLO
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix
rows=[r for r in csv.DictReader(open('map.csv')) if r['old_split'] in ('test','val')]
old=YOLO('old_yolov8n_cls_best.pt'); new=YOLO('/home/claude/olv_app/models/olv_yolo11n_loin.pt')
NEW={0:'oeil_de_paon',1:'aculus_olearius'}
res=[]
for r in rows:
    p='img/'+r['file']
    o=old.predict(p,imgsz=224,verbose=False)[0]; po=o.names[int(o.probs.top1)]
    d=new.predict(p,imgsz=960,conf=0.25,verbose=False,device='cpu')[0]
    if len(d.boxes)==0: pn='sain'
    else:
        c=int(d.boxes.cls[int(d.boxes.conf.argmax())]); pn=NEW.get(c,'autre')
    res.append((r['file'],r['old_split'],r['old_label'],po,pn))
import json; json.dump(res,open('res.json','w'))
labs=['aculus_olearius','oeil_de_paon','sain']
for split in ('test','val','test+val'):
    S=[x for x in res if x[1] in split.split('+')]
    y=[x[2] for x in S]; a=[x[3] for x in S]; b=[x[4] for x in S]
    print(f'== {split} n={len(S)}', collections.Counter(y))
    for nm,pr in (('ancien classifieur YOLOv8n-cls',a),('detecteur actuel YOLO11n vue lointaine',b)):
        print(f'{nm}: acc={accuracy_score(y,pr):.3f} macroF1={f1_score(y,pr,labels=labs,average="macro",zero_division=0):.3f}')
        print(classification_report(y,pr,labels=labs,zero_division=0,digits=3))
        print(confusion_matrix(y,pr,labels=labs+['autre']) if 'autre' in pr else confusion_matrix(y,pr,labels=labs))
