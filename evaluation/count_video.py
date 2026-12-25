"""Comptage des pistes ByteTrack sur la video simulee."""
import json,sys,time
from collections import defaultdict,Counter
import numpy as np
from ultralytics import YOLO
from evaluate import W,N,U,DEV,HERE
o={}
for m in('far','ex42','ex7'):
    t=time.time(); votes=defaultdict(lambda:np.zeros(7));fr=defaultdict(list)
    for i,r in enumerate(YOLO(W[m]).track(source=U+'videos/simulation_drone.mp4',tracker='bytetrack.yaml',persist=True,stream=True,conf=.35,imgsz=960,device=DEV,verbose=False)):
        if r.boxes is not None and r.boxes.id is not None:
            for tid,c,cf in zip(r.boxes.id.int().tolist(),r.boxes.cls.int().tolist(),r.boxes.conf.tolist()): votes[tid][c]+=cf;fr[tid].append(i)
    c=Counter(N[int(votes[k].argmax())] for k in fr if len(fr[k])>=5); o[m]=dict(c); print(m,sum(c.values()),dict(c),round(time.time()-t),flush=True)
json.dump(o,open(HERE/'video.json','w'))
