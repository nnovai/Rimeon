"""Pair identical coarse frames; adaptive runs get an additional 192px image."""
from pathlib import Path
from prep29 import D,read,entries,np
import io,json,hashlib,subprocess,re,os,sys

def build():
    for v in ['28','29']:
        subprocess.run(['g++','-std=c++17','-O3','-march=native','-ffast-math',
                        '-mprefer-vector-width=512','photo'+v+'.cpp','-o',str(D/('p'+v))],check=True)

def frames(name):
    return np.memmap(D/(name+'.pair'),'u1','r').reshape(-1,5*27648)

def run(mode,x):
    v='28' if mode=='28' else '29'
    cmd=[str(D/('p'+v)),v+'.bin']+([] if v=='28' else ['--'+mode])
    data=x if mode in ('on','memory') else x[:,:27648]
    p=subprocess.run(cmd,input=data.tobytes(),capture_output=True,check=True)
    result=np.loadtxt(io.BytesIO(p.stdout),ndmin=2)
    assert len(result)==len(x) and np.isfinite(result).all()
    assert np.max(abs(result[:,3:7].sum(1)-1))<1.e-5
    rss=int(re.search(rb'VmHWM:\s+(\d+)',p.stderr)[1])
    return result,rss

def evaluate():
    cpu=min(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{cpu})
    labels=entries()
    labels['fresh']=read('fresh29.json')
    results={'cpu':cpu,'tests':{},'runs':[]}
    modes=['28','off','map','on']
    for name in ['whole','coco','crop','legacy','fresh']:
        x=frames(name)
        y=np.array([r[2] for r in labels[name]])
        record={'hash':hashlib.sha256(x).hexdigest()}
        for mode in modes:
            a,rss=run(mode,x)
            pred=a[:,0].astype(int)
            record[mode]=pred.tolist()
            if mode=='on':
                record['reads']=a[:,7].astype(int).tolist()
                record['point']=a[:,1].astype(int).tolist()
                record['second']=a[:,8].astype(int).tolist()
            if mode=='28' and name!='fresh':
                assert record[mode]==read('results28.json')['tests'][name]['28']
            print(name,mode,int((pred==y).sum()),'tp',int(((pred==1)&(y==1)).sum()),
                  'fp',int(((pred==1)&(y!=1)).sum()),flush=True)
        results['tests'][name]=record
    x=frames('whole')
    for i,mode in enumerate(['28','off','on','on','off','28']):
        ix=np.random.default_rng(29+i//3).permutation(len(x))
        a,rss=run(mode,x[np.r_[ix[:32],ix]])
        assert np.array_equal(a[32:,0],np.array(results['tests']['whole'][mode])[ix])
        results['runs'].append({'mode':mode,'hwm':rss,'us':a[32:,2].tolist()})
        print(i,mode,'median us',np.median(a[32:,2]),'KiB',rss,flush=True)
    # An exact duplicate must hit, one changed byte on either scale must miss.
    sample=x[[0,0,0,0,1,1]].copy()
    sample[2:4,-1]^=1
    sample[3,0]^=1
    cached,_=run('memory',sample)
    plain,_=run('on',sample)
    assert cached[:,-1].tolist()==[0,1,0,0,0,1]
    assert np.allclose(cached[:,3:7],plain[:,3:7],atol=1e-6)
    results['memory_hits']=cached[:,-1].astype(int).tolist()
    Path('results29.json').write_text(json.dumps(results,separators=(',',':'))+'\n')

if __name__=='__main__':
    if '--no-build' not in sys.argv:build()
    evaluate()
