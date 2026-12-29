"""Stage 96px BGR views for 0.28. One enrollment per source photo."""
import cv2 as cv
import numpy as np
from pathlib import Path
import json, hashlib, tarfile, sys, time
import xml.etree.ElementTree as ET
from collections import Counter
from data27 import signature, LABELS

D=Path('../data28')
D.mkdir(exist_ok=True)
cv.setNumThreads(1)
def read(name):
    return json.loads(Path(name).read_text())

def parse_voc(raw):
    node=ET.fromstring(raw)
    fid=node.findtext('source/flickrid')
    if not fid or not fid.isdigit():fid=None
    boxes=[]
    for o in node.findall('object'):
        label=o.findtext('name')
        if label in LABELS[1:]:
            x,y,r,b=[round(float(o.findtext('bndbox/'+k))) for k in ['xmin','ymin','xmax','ymax']]
            boxes.append([LABELS.index(label),x-1,y-1,r,b])
    return fid,boxes

def source(path,ids=None,growing=False):
    anns={}
    with tarfile.open(path,'r:') as t:
        while True:
            if growing:
                while path.stat().st_size<t.offset+512:
                    time.sleep(1)
            m=t.next()
            if not m:break
            stem=Path(m.name).stem
            if ids is not None and stem not in ids:continue
            if growing:
                while path.stat().st_size<m.offset_data+m.size:
                    time.sleep(1)
            if m.name.endswith('.xml'):
                anns[stem]=parse_voc(t.extractfile(m).read())
            if m.name.endswith('.jpg') and '/JPEGImages/' in m.name:
                yield stem,*anns[stem],t.extractfile(m).read()
                if ids is None and len(anns)==1:return
                del anns[stem]

def region(box,w,h):
    y,x,a,r,b=box
    dx=(r-x)*.17
    dy=(b-a)*.17
    return [max(0,round(x-dx)),max(0,round(a-dy)),min(w,round(r+dx)),min(h,round(b+dy))]

class Stage:
    def __init__(self,name):
        self.name=name
        self.rows=[]
        self.f=(D/(name+'.raw')).open('wb')
    def add(self,key,raw,fid,boxes,old=None):
        im=cv.imdecode(np.frombuffer(raw,'u1'),cv.IMREAD_COLOR|cv.IMREAD_IGNORE_ORIENTATION)
        if im is None:
            if old:raise ValueError(key)
            return
        h,w=im.shape[:2]
        if old:
            y,rect,split,digest=old
            assert hashlib.sha256(raw).hexdigest()==digest
        else:
            split='train'
            digest=hashlib.sha256(raw).hexdigest()
            valid=[z for z in boxes if min(z[3]-z[1],z[4]-z[2])>=16 and (z[3]-z[1])*(z[4]-z[2])>=.009*w*h]
            if boxes and not valid:return
            if valid:
                best=max(valid,key=lambda z:(z[3]-z[1])*(z[4]-z[2])*(1 if z[0]==1 else 2))
                y=best[0]
                rect=region(best,w,h)
            else:
                y,rect=0,None
        full=cv.resize(im,(96,96),interpolation=cv.INTER_AREA)
        crop=full
        if rect is not None:
            x,a,r,b=rect
            crop=cv.resize(im[a:b,x:r],(96,96),interpolation=cv.INTER_AREA)
        sig=[signature(i) for i in (full,cv.flip(full,1),crop,cv.flip(crop,1))]
        norm=[[k,round(x/w,6),round(a/h,6),round(r/w,6),round(b/h,6)] for k,x,a,r,b in boxes if k==y]
        self.rows.append([key,digest,y,split,fid,sig,norm,rect])
        self.f.write(full.tobytes())
        self.f.write(crop.tobytes())
        if len(self.rows)%2000==0:print(self.name,len(self.rows),flush=True)
    def finish(self):
        self.f.close()
        print(self.name,len(self.rows),Counter(r[2] for r in self.rows),flush=True)
        (D/(self.name+'.json')).write_text(json.dumps(self.rows))

def old():
    s=Stage('old')
    for p,d,y,k in read('data.json'):
        s.add(p,(Path('..')/p).read_bytes(),None,[],(y,None,['train','val','pilot','test'][k],d))
    rows={k:(y,rect,sp,d) for k,d,y,sp,rect in read('manifest27.json')}
    for t in ['voc07full','voc07test']:
        for k,fid,z,raw in source(Path('../data27/'+t+'.tar'),rows):
            s.add('07/'+k,raw,fid,z,rows[k])
    assert len(s.rows)==5708
    s.finish()

def voc12(growing=False):
    s=Stage('voc12')
    for k,fid,z,raw in source(D/'voc12.tar',growing=growing):
        s.add('12/'+k,raw,fid,z)
    s.finish()

if __name__=='__main__':
    if sys.argv[1]=='old':old()
    elif sys.argv[1]=='voc12':voc12('--stream' in sys.argv)
