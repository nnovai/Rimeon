"""Previously unevaluated COCO shard, separate from training and calibration."""
import pyarrow.parquet as pq
import numpy as np
import cv2 as cv
from prep29 import D,read,hashlib,Path,json
from prep28 import signature
from enroll28 import Index
from collections import Counter
import random

def prepare():
    # Exclude every staged source, including discarded samples and previous tests.
    known=Index()
    for stage in ['old','voc12','c0','c1','c2','c3']:
        for r in read('../data28/'+stage+'.json'):known.insert(r,True)
    path=D/'c4.pq'
    cand=[]
    for batch in pq.ParquetFile(path).iter_batches(48,columns=['image_id','width','height','objects'],use_threads=False):
        for r in batch.to_pylist():
            obj=r['objects']
            labels=set(obj['category'])&{0,1,2}
            if len(labels)>1:continue
            y=(1,3,2)[next(iter(labels))] if labels else 0
            w,h=r['width'],r['height']
            boxes=[[y,round(x/w,6),round(a/h,6),round(b/w,6),round(c/h,6)] for k,(x,a,b,c) in zip(obj['category'],obj['bbox']) if k in labels]
            if y and not any((b-x)*(c-a)>=.009 and (b-x)*w>=16 and (c-a)*h>=16 for _,x,a,b,c in boxes):continue
            cand.append((r['image_id'],y,boxes))
    random.Random(29).shuffle(cand)
    raw={}
    wanted={v[0] for v in cand}
    for batch in pq.ParquetFile(path).iter_batches(48,columns=['image_id','image'],use_threads=False):
        for r in batch.to_pylist():
            if r['image_id'] in wanted:raw[r['image_id']]=r['image']['bytes']
    counts=Counter()
    ledger=[]
    with (D/'fresh.pair').open('wb') as f:
        for k,y,boxes in cand:
            if counts[y]>=180:continue
            data=raw[k]
            h=hashlib.sha256(data).hexdigest()
            im=cv.imdecode(np.frombuffer(data,'u1'),cv.IMREAD_COLOR|cv.IMREAD_IGNORE_ORIENTATION)
            coarse=cv.resize(im,(96,96),interpolation=cv.INTER_AREA)
            sig=[signature(coarse),signature(cv.flip(coarse,1))]
            key='coco/'+str(k)
            if not known.insert([key,h,y,'test',None,sig]):continue
            counts[y]+=1
            coarse.tofile(f)
            cv.resize(im,(192,192),interpolation=cv.INTER_AREA).tofile(f)
            ledger.append([key,h,y,boxes])
    print(counts,flush=True)
    Path('fresh29.json').write_text(json.dumps(ledger,separators=(',',':'))+'\n')

if __name__=='__main__':prepare()
