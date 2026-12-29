"""Audit sizes, disjointness and measurements without downloading any images."""
import numpy as np
from collections import Counter
import json,hashlib
from pathlib import Path
from weights28 import decode

def read(file):
    return json.loads(Path(file+'.json').read_text())

def metrics(labels,pred):
    y=np.array([r[2] for r in labels])
    assert len(pred)==len(y) and set(pred)<=set(range(4))
    cm=np.bincount(4*y+np.array(pred),minlength=16).reshape(4,4)
    return cm

def points(labels,pred):
    center=auto=off=found=pos=0
    for (_,_,y,boxes),k in zip(labels,pred):
        assert 0<=k<36
        if not y:continue
        assert boxes
        pos+=1
        def hit(x,y):
            return any(a<=x<=r and b<=y<=s for _,a,b,r,s in boxes)
        mid=hit(.5,.5)
        peak=hit((k%6+.5)/6,(k//6+.5)/6)
        center+=mid
        auto+=peak
        off+=not mid
        found+=peak and not mid
    return pos,center,auto,off,found

def timings(runs,version):
    rr=[r for r in runs if r['v']==version]
    assert len(rr)==2 and all(len(r['us'])==876 for r in rr)
    ms=np.concatenate([r['us'] for r in rr])/1000
    assert np.isfinite(ms).all() and ms.min()>0
    return np.median(ms),np.quantile(ms,.95),np.mean([r['peak_kib'] for r in rr])/1024

def audit():
    blob=decode()
    assert len(blob)==468188<500000
    train=read('manifest28')
    hashes={r[1] for r in train}
    assert len(train)==len(hashes)==20410
    assert Counter(r[2] for r in train if r[3]=='train')=={0:8597,1:8530,2:1925,3:948}
    assert len({r[0] for r in train})==20410
    labels=read('eval28')
    assert not hashes.intersection({r[1] for s in labels.values() for r in s})
    assert not {r[1] for r in labels['coco']}.intersection({r[1] for r in labels['legacy']+labels['crop']})
    assert {r[1] for r in labels['whole']}<={r[1] for r in labels['crop']}
    training=read('train28')
    assert [e['epoch'] for e in training]==list(range(8))
    print('Model',len(blob),'epoch',min(training[1:],key=lambda e:e['score'])['epoch'])
    results=read('results28')
    for name,L in labels.items():
        test=results['tests'][name]
        assert len(set(r[1] for r in L))==len(L)==len(test['peak'])
        for v in ('27','28','uniform') if name=='whole' else ('27','28'):
            cm=metrics(L,test[v])
            print(name,v,cm.trace(),cm.sum(),round(100*cm.trace()/cm.sum(),2),cm.tolist())
        if name in ('whole','coco'):print('focus',points(L,test['peak']))
    assert results['tests']['whole']['27']==[r[3] for r in read('whole27')]
    assert results['tests']['legacy']['27']+results['tests']['crop']['27']==read('scores27')['27_fast']
    for v in ('27','28'):print(v,'median p95 hwm',timings(results['runs'],v))

if __name__=='__main__':audit()
