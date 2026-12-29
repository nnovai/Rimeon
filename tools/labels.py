"""Build multi-label targets for frozen feature maps from VOC annotations.
Boxes have normalized half-open xyxy coordinates. Difficult labels are unknown,
not negatives. A small target is assigned its center cell on every level.
"""
import argparse, json, hashlib
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

CLASSES = ('person','car','bicycle')
def voc_objects(path):
    root = ET.parse(path).getroot()
    w,h = (int(root.findtext('size/'+k)) for k in ('width','height'))
    if w<=0 or h<=0: raise ValueError('invalid image size')
    out=[]
    for obj in root.findall('object'):
        name=obj.findtext('name')
        if name not in CLASSES: continue
        b=obj.find('bndbox')
        if b is None: raise ValueError('missing box')
        x0,y0,x1,y1=(float(b.findtext(k)) for k in ('xmin','ymin','xmax','ymax'))
        box=[max(0,(x0-1)/w),max(0,(y0-1)/h),min(1,x1/w),min(1,y1/h)]
        if box[2]<=box[0] or box[3]<=box[1]: raise ValueError('invalid box')
        out.append({'class':name,'box':box,'difficult':obj.findtext('difficult','0')=='1'})
    return out

def targets(objects,size):
    """Return local [H,W,3] and image-level [3] labels: 1, 0, -1 (ignore)."""
    local=np.zeros((size,size,3),dtype=np.int8)
    glob=np.zeros(3,dtype=np.int8)
    for difficult in (True,False):
        for obj in objects:
            if bool(obj.get('difficult',False)) != difficult: continue
            c=CLASSES.index(obj['class']); x0,y0,x1,y1=obj['box']
            if not (0<=x0<x1<=1 and 0<=y0<y1<=1): raise ValueError('bad normalized box')
            # center-of-cell coverage plus guaranteed object center
            xs=(np.arange(size)+.5)/size; ys=xs
            mask=(ys[:,None]>=y0)&(ys[:,None]<y1)&(xs[None,:]>=x0)&(xs[None,:]<x1)
            mask[min(size-1,int((y0+y1)*size/2)),min(size-1,int((x0+x1)*size/2))]=True
            if difficult:
                local[:,:,c][mask & (local[:,:,c]==0)]=-1
                if glob[c]==0:glob[c]=-1
            else:
                local[:,:,c][mask]=1;glob[c]=1
    return local,glob

def manifest(root, splitfile):
    root=Path(root)
    ids=[l.split()[0] for l in Path(splitfile).read_text().splitlines() if l.strip()]
    if len(ids)!=len(set(ids)):raise ValueError('duplicate image IDs')
    out=[]
    for i in ids:
        if Path(i).name!=i:raise ValueError('unsafe image ID')
        img=root/'JPEGImages'/f'{i}.jpg'
        xml=root/'Annotations'/f'{i}.xml'
        out.append({'id':i,'sha256':hashlib.sha256(img.read_bytes()).hexdigest(),'image':str(img),'objects':voc_objects(xml)})
    hashes=[x['sha256'] for x in out]
    if len(hashes)!=len(set(hashes)):raise ValueError('exact duplicates inside split')
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('voc_root');p.add_argument('split_file');p.add_argument('output')
    a=p.parse_args();Path(a.output).write_text(json.dumps(manifest(a.voc_root,a.split_file),indent=2))
