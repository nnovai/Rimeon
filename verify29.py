"""Replay the archived full frames with no access to training inputs."""
from bench29 import run,frames,build,read,D,hashlib
from prep29 import prepare,save
import sys

def replay(name):
    if name=='fresh':
        import pyarrow.parquet as pq
        rows=read('fresh29.json')
        keys={r[0] for r in rows}
        images={}
        for b in pq.ParquetFile(D/'c4.pq').iter_batches(48,columns=['image_id','image'],use_threads=False):
            for item in b.to_pylist():
                key='coco/'+str(item['image_id'])
                if key in keys:images[key]=item['image']['bytes']
        save(name,rows,images.__getitem__)
    elif name=='whole':
        prepare(['whole'])
    else:raise ValueError('Choose whole or fresh')
    target=read('results29.json')['tests'][name]
    x=frames(name)
    assert hashlib.sha256(x).hexdigest()==target['hash']
    for mode in ('28','off','map','on'):
        a,_=run(mode,x)
        assert a[:,0].astype(int).tolist()==target[mode]
        if mode=='on':
            assert a[:,7].astype(int).tolist()==target['reads']
            assert a[:,1].astype(int).tolist()==target['point']
        print(name,mode,len(a),'OK',flush=True)

if __name__=='__main__':
    build()
    for name in sys.argv[1:] or ['whole']:replay(name)
