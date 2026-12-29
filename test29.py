"""Offline result, checkpoint and split consistency. Requires NumPy only."""
import json,hashlib
from pathlib import Path
import numpy as np
from weights29 import decode

def get(name):
    return json.loads(Path(name+'.json').read_text())

def tables():
    ledger=get('eval28')
    ledger['fresh']=get('fresh29')
    return ledger

def matrix(rows,pred):
    y=np.array([r[2] for r in rows])
    assert len(pred)==len(y) and set(pred)<=set(range(4))
    return np.bincount(4*y+np.asarray(pred),minlength=16).reshape(4,4)

def hit(rows,peaks):
    pos=correct=center=0
    for (_,h,y,boxes),k in zip(rows,peaks):
        if y==0:continue
        x,a=(k%6+.5)/6,(k//6+.5)/6
        pos+=1
        correct+=any(l<=x<=r and t<=a<=b for _,l,t,r,b in boxes)
        center+=any(l<=.5<=r and t<=.5<=b for _,l,t,r,b in boxes)
    return [pos,correct,center]

def speed(res,mode):
    runs=[r for r in res['runs'] if r['mode']==mode]
    assert len(runs)==2 and all(len(r['us'])==876 for r in runs)
    ms=np.concatenate([r['us'] for r in runs])/1000
    assert np.isfinite(ms).all() and ms.min()>0
    return [float(np.median(ms)),float(np.percentile(ms,95)),float(np.mean([r['hwm'] for r in runs])/1024)]

def audit():
    blob=decode()
    assert len(blob)==468740<500000
    check=min(get('refine29'),key=lambda t:t['loss'])
    assert hashlib.sha256(blob[:-32]).hexdigest()==check['checkpoint']
    assert len(get('train29'))==9 and len(get('refine29'))==8
    train=get('manifest28')
    assert len({r[1] for r in train if r[3]=='train'})==20000
    assert len({r[1] for r in train})==20410
    ledger=tables()
    assert not {r[1] for r in train}&{r[1] for rows in ledger.values() for r in rows}
    assert not {r[1] for r in ledger['fresh']}&{r[1] for rows in get('eval28').values() for r in rows}
    result=get('results29')
    assert result['memory_hits']==[0,1,0,0,0,1]
    assert set(result['tests'])==set(ledger)
    for key,rows in ledger.items():
        t=result['tests'][key]
        if key!='fresh':assert t['28']==get('results28')['tests'][key]['28']
        assert len(rows)==len(t['reads'])==len(t['point'])==len(t['second'])
        assert set(t['reads'])<={0,1,2}
        assert all(0<=a<36 and 0<=b<36 and a!=b for a,b in zip(t['point'],t['second']))
        for name in ('28','off','map','on'):
            cm=matrix(rows,t[name])
            print(key,name,cm.trace(),len(rows),'recall',cm[1,1],cm[1].sum(),'FP',cm[:,1].sum()-cm[1,1])
        if key not in ('legacy','crop'):print('points',hit(rows,t['point']))
        print('reads',np.bincount(t['reads']))
    for mode in ('28','off','on'):print(mode,speed(result,mode))

if __name__=='__main__':audit()
