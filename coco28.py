from prep28 import D, Stage
import pyarrow.parquet as pq
import sys,time

def coco(i):
    name='c'+str(i)
    path=D/(name+'.pq')
    if not path.exists():raise FileNotFoundError(path)
    s=Stage(name)
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64,use_threads=False):
        for r in batch.to_pylist():
            objs=r['objects']
            z=[]
            for cat,box in zip(objs['category'],objs['bbox']):
                if cat in (0,1,2):
                    x,y,a,b=box
                    assert x<=a and y<=b
                    z.append([(1,3,2)[cat],round(x),round(y),round(a),round(b)])
            s.add('coco/'+str(r['image_id']),r['image']['bytes'],None,z)
    s.finish()
if __name__=='__main__':
    for k in sys.argv[1:]:coco(int(k))
