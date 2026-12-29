"""Rebuild evaluation inputs. Labels/boxes are consulted only outside the CNN."""
import hashlib,json,io,re,subprocess,random,os
import numpy as np
from pathlib import Path
from prep28 import D,read
from enroll28 import Index
from collections import Counter

def dump(name,obj):
    Path(name).write_text(json.dumps(obj,separators=(',',':'))+'\n')

def stage(name):
    return np.memmap(D/(name+'.raw'),'u1','r').reshape(-1,2,27648)

def prepare():
    rows=read(D/'old.json')
    by_id={r[0]:i for i,r in enumerate(rows)}
    arr=stage('old')
    def entry(r,view):
        return [r[0],r[1],r[2],r[6] if view==0 else []]
    def make(keys,view):
        ids=[by_id[k] for k in keys]
        assert all(rows[i][3]=='test' for i in ids)
        return [entry(rows[i],view) for i in ids],arr[ids,view]
    sets={}
    sets['whole']=make(['07/'+r[0] for r in read('whole27.json')],0)
    sets['crop']=make(['07/'+r[0] for r in read('manifest27.json') if r[3]=='test'],1)
    sets['legacy']=make([r[0] for r in read('data.json') if r[3]==3],0)
    idx=Index()
    for src in ['old','voc12','c0','c1']:
        for r in read(D/(src+'.json')):idx.insert(r,True)
    # Additional disjoint COCO train shards. Exclude mixed target categories.
    import pyarrow.parquet as pq
    candidates=[];raw=[]
    for src in ['c2','c3']:
        cats={}
        for batch in pq.ParquetFile(D/(src+'.pq')).iter_batches(columns=['image_id','objects']):
            for a in batch.to_pylist():
                cats['coco/'+str(a['image_id'])]=set(a['objects']['category'])&{0,1,2}
        x=stage(src)
        for j,r in enumerate(read(D/(src+'.json'))):
            if len(cats[r[0]])>1 or not idx.insert(r):continue
            candidates.append(entry(r,0));raw.append(x[j,0])
    ids=list(range(len(raw)))
    random.Random(28).shuffle(ids)
    counts=Counter()
    keep=[]
    for k in ids:
        y=candidates[k][2]
        if counts[y]>=175:continue
        counts[y]+=1
        keep.append(k)
    sets['coco']=([candidates[k] for k in keep],np.stack([raw[k] for k in keep]))
    ledger={}
    for name,(labels,frames) in sets.items():
        ledger[name]=labels
        (D/(name+'.bgr')).write_bytes(frames.tobytes())
        print(name,Counter(r[2] for r in labels),flush=True)
    dump('eval28.json',ledger)

def compile_engine():
    subprocess.run(['g++','-O3','-std=c++17','-march=native','-ffast-math',
                    '-mprefer-vector-width=512','photo28.cpp','-o',str(D/'photo28')],check=True)

def run(version,data,uniform=False):
    cmd=[str(D/'photo28'),version+'.bin']
    if uniform:cmd.append('--uniform')
    p=subprocess.run(cmd,input=data,capture_output=True,check=True)
    a=np.loadtxt(io.BytesIO(p.stdout)).reshape(-1,7)
    assert len(a)*27648==len(data) and np.isfinite(a).all()
    assert np.max(abs(a[:,3:].sum(1)-1))<.00001
    hwm=int(re.search(rb'VmHWM:\s+(\d+)',p.stderr)[1])
    return a,hwm

def benchmark():
    compile_engine()
    cpu=min(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{cpu})
    ledger=read('eval28.json')
    results={'cpu':cpu,'runs':[],'tests':{}}
    test=results['tests']
    for name,labels in ledger.items():
        data=(D/(name+'.bgr')).read_bytes()
        assert len(data)==27648*len(labels)
        test[name]={'digest':hashlib.sha256(data).hexdigest()}
        for v in ('27','28','uniform') if name=='whole' else ('27','28'):
            a,_=run('27' if v=='27' else '28',data,v=='uniform')
            test[name][v]=a[:,0].astype(int).tolist()
            if v=='28':test[name]['peak']=a[:,1].astype(int).tolist()
        print(name, {k:sum(int(r[2]==p) for r,p in zip(labels,v)) for k,v in test[name].items() if k in ['27','28','uniform']},flush=True)
    frames=np.fromfile(D/'whole.bgr','u1').reshape(-1,27648)
    for i,v in enumerate(('27','28','28','27')):
        ix=np.random.default_rng(28+i//2).permutation(len(frames))
        sample=frames[np.r_[ix[:32],ix]]
        a,ram=run(v,sample.tobytes())
        assert np.array_equal(a[32:,0],np.array(test['whole'][v])[ix])
        results['runs'].append(dict(v=v,peak_kib=ram,us=a[32:,2].tolist()))
        print(i,v,np.median(a[32:,2]),ram,flush=True)
    dump('results28.json',results)

if __name__=='__main__':
    prepare()
    benchmark()
