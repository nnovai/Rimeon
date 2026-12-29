"""Compile the offline report solely from the final benchmark and training logs."""
from test29 import get,audit,tables,matrix,speed,hit,np,Path,json

def render():
    audit()
    res=get('results29')
    out={}
    for name,rows in tables().items():
        t=res['tests'][name]
        block={m:matrix(rows,t[m]).tolist() for m in ['28','off','map','on']}
        block['views']=np.bincount(t['reads'],minlength=3).tolist()
        if name in ['whole','fresh','coco']:block['focus']=hit(rows,t['point'])
        block['changed']=sum(a!=b for a,b in zip(t['on'],t['off']))
        block['won']=sum(a==r[2] and b!=r[2] for r,a,b in zip(rows,t['on'],t['off']))
        block['lost']=sum(a!=r[2] and b==r[2] for r,a,b in zip(rows,t['on'],t['off']))
        out[name]=block
    doc={'heat':np.bincount(res['tests']['whole']['point'],minlength=36).tolist(),'sets':out,'time':{m:speed(res,m) for m in ('28','off','on')},
         'runs':[[r['mode'],float(np.median(r['us'])/1000),r['hwm']] for r in res['runs']],
         'cal':get('calibration29'),'log':get('refine29'),'stage':get('train29')}
    css=Path('report28.template.html').read_text().split('<style>')[1].split('</style>')[0]
    s=Path('report29.template.html').read_text().replace('@@styles@@',css)
    Path('Rimeon-0.29.html').write_text(s.replace('@@data@@',json.dumps(doc,ensure_ascii=False)))

if __name__=='__main__':render()
