"""Rebuild full-frame and ROI test inputs at two scales directly from sources."""
from pathlib import Path
import cv2 as cv
import json, tarfile, hashlib, sys
import numpy as np

D=Path('../data29')
D.mkdir(exist_ok=True)
cv.setNumThreads(1)

def read(p):
    return json.loads(Path(p).read_text())

def entries():
    sets=read('eval28.json')
    sets['val']=[[k,h,y,z] for k,h,y,s,src,i,z,r in read('manifest28.json') if s=='val' and k.startswith('07/')]
    return sets

def save(name,rows,source,rects=None):
    with (D/(name+'.pair')).open('wb') as out:
        digest=hashlib.sha256()
        for key,h,_,_ in rows:
            raw=source(key)
            assert hashlib.sha256(raw).hexdigest()==h
            im=cv.imdecode(np.frombuffer(raw,'u1'),cv.IMREAD_COLOR|cv.IMREAD_IGNORE_ORIENTATION)
            if rects:
                x,y,r,b=rects[key]
                im=im[y:b,x:r]
            for n in (96,192):
                v=cv.resize(im,(n,n),interpolation=cv.INTER_AREA).tobytes()
                if n==96:digest.update(v)
                out.write(v)
    if name not in ('val','fresh'):
        assert digest.hexdigest()==read('results28.json')['tests'][name]['digest']
    print('ready',name,len(rows),flush=True)

def prepare(names):
    sets=entries()
    for a,groups in [('full',['val']),('test',['whole','crop'])]:
        if not set(groups).intersection(names):continue
        with tarfile.open('../data27/voc07'+a+'.tar','r:') as t:
            files={Path(m.name).stem:m for m in t if m.name.endswith('.jpg')}
            for name in groups:
                if name in names:
                    rects={'07/'+r[0]:r[4] for r in read('manifest27.json')} if name=='crop' else None
                    save(name,sets[name],lambda key:t.extractfile(files[key.split('/')[1]]).read(),rects)
    if 'legacy' in names:
        save('legacy',sets['legacy'],lambda k:(Path('..')/k).read_bytes())
    if 'coco' in names:
        import pyarrow.parquet as pq
        wanted={r[0] for r in sets['coco']}
        jpg={}
        for n in (2,3):
            for batch in pq.ParquetFile('../data28/c%d.pq'%n).iter_batches(64,columns=['image_id','image'],use_threads=False):
                for row in batch.to_pylist():
                    key='coco/'+str(row['image_id'])
                    if key in wanted:jpg[key]=row['image']['bytes']
        save('coco',sets['coco'],jpg.__getitem__)

if __name__=='__main__':prepare(sys.argv[1:] or list(entries()))
