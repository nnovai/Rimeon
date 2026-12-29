import json, hashlib, subprocess
from pathlib import Path
import numpy as np
from tools.train_head import metrics, predict, split_check,load

D=Path('build')
def read(p):return json.loads(Path(p).read_text())
te=load(D/'test.npz')
split_check(te,load(D/'train.npz'),load(D/'val.npz'))
y=te['y']
idx={h:i for i,h in enumerate(te['ids'])}
old=read('eval28.json')['whole']
subset=[idx[r[1]] for r in old]
truth=np.array([r[2] for r in old])
known=(y>=0).all(1)
out={'files':{},'n':len(y),'fully_labeled':int(known.sum()),'legacy_n':len(old)}
for file in ['29.bin','head30.bin','../test.tar','../train.tar']:
    with open(file,'rb') as f:out['files'][file]=hashlib.file_digest(f,'sha256').hexdigest()
w=np.fromfile('head30.bin','<f4',offset=16)
heads={6:(w[:384].reshape(128,3),w[384:387]),12:(w[387:531].reshape(48,3),w[531:534])}
assert len(w)==540
def run(mode):
    base=mode=='on'
    cmd=['./photo29','29.bin','--on'] if base else ['./photo30','29.bin','head30.bin',mode]
    with (D/('test.pair' if base else 'test.bgr')).open('rb') as f:
        r=subprocess.run(['/usr/bin/time','-f','%M',*cmd],stdin=f,capture_output=True,check=True)
    a=np.loadtxt(r.stdout.splitlines())
    us=a[:,2 if base else 0]
    result={'peak_kib':int(r.stderr.splitlines()[-1]),'median_us':float(np.median(us)),'p95_us':float(np.percentile(us,95))}
    if base:
        top=a[:,0].astype(int)
        result['matches_archive']=int((top[subset]==read('results29.json')['tests']['whole']['on']).sum())
        p=(top[:,None]==np.arange(1,4))
    else:
        z=a[:,1:].reshape(-1,3,5)
        scores=z[:,:,0];p=z[:,:,1].astype(bool)
        th=w[534:537] if mode=='coarse' else w[537:]
        py=predict(te,heads,mode)
        err=float(abs(py-scores).max())
        assert err<1e-5 and np.array_equal(py>=th,p)
        result['max_error']=err
        # For the legacy forced-choice task choose the largest positive margin.
        top=np.where(p.any(1),1+(scores-th).argmax(1),0)
    result['legacy_correct']=int((top[subset]==truth).sum())
    result['legacy_person_fp']=int(((truth!=1)&(top[subset]==1)).sum())
    result['exact']=int((p[known]==y[known]).all(1).sum())
    result['multi_predictions']=int((p.sum(1)>1).sum())
    result['classes']=metrics(p,y,.5)
    result['macro_f1']=float(np.mean([2*m['tp']/(2*m['tp']+m['fn']+m['fp']) for m in result['classes']]))
    print(mode,result,flush=True)
    return result
for mode in ['on','dual','coarse']:
    out[mode]=run(mode)
    (D/'progress.json').write_text(json.dumps(out,indent=2))
Path('results30.json').write_text(json.dumps(out,indent=2)+'\n')
