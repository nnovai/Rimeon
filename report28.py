from test28 import read,metrics,points,timings,audit
from pathlib import Path
import json
import numpy as np
from collections import Counter

def create():
    audit()
    res=read('results28')
    labels=read('eval28')
    data={}
    for name,L in labels.items():
        r=res['tests'][name]
        data[name]={v:metrics(L,r[v]).tolist() for v in ['27','28']}
        if name in ('whole','coco'):data[name]['point']=points(L,r['peak'])
    q=res['tests']['whole']
    changed=sum(a!=b for a,b in zip(q['28'],q['uniform']))
    wins=sum(a!=b and a==r[2] for a,b,r in zip(q['28'],q['uniform'],labels['whole']))
    uniform=metrics(labels['whole'],q['uniform'])
    timing=[list(timings(res['runs'],v)) for v in ('27','28')]
    log=read('train28')
    model={'sets':data,'speed':timing,'changed':changed,'wins':wins,
           'ablation':int(uniform.trace()),'epochs':log,'cpu':res['cpu'],
           'classes':dict(Counter(r[2] for r in read('manifest28') if r[3]=='train'))}
    page=Path('report28.template.html').read_text()
    Path('Rimeon-0.28.html').write_text(page.replace('@@data@@',json.dumps(model,ensure_ascii=False)))

if __name__=='__main__':create()
