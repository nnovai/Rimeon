"""Validate packed decisions before touching test labels. Run native inference once."""
import numpy as np
import subprocess,hashlib,json
from pathlib import Path
from tools.train_head import metrics
D=Path('build31')
def read(f):return json.loads(Path(f).read_text())
def run(s):
    with (D/(s+'.bgr')).open('rb') as f:
        p=subprocess.run(['/usr/bin/time','-f','%M','./photo31','31.bin'],stdin=f,capture_output=True,check=True)
    return np.loadtxt(p.stdout.splitlines()),int(p.stderr)
cal=read('31.json')
blob=Path('31.bin').read_bytes()
assert hashlib.sha256(blob).hexdigest()==cal['sha256'] and len(blob)<500000
v,_=run('val')
z=np.loadtxt(D/'val31.txt')
z[:,1]+=cal['bias']
err=float(np.abs(v[:,4:11]-z).max())
assert err<.0001 and np.array_equal(v[:,0],z[:,:4].argmax(1))
assert np.array_equal(v[:,1:4],z[:,4:]>=cal['thresholds'])
print('validation parity',err,flush=True)
ids={s:np.load('build/'+s+'.npz')['ids'].tolist() for s in ['train','val','test']}
all_ids=sum(ids.values(),[])
assert len(set(all_ids))==len(all_ids)
old=read('eval28.json')['whole']
idx={h:i for i,h in enumerate(ids['test'])}
subset=[idx[r[1]] for r in old]
assert len(set(subset))==876
t=np.array([r[2] for r in old])
a,rss=run('test')
assert a.shape==(4784,12) and np.isfinite(a).all()
p=a[subset,0].astype(int)
cm=np.bincount(4*t+p,minlength=16).reshape(4,4)
y=np.load('build/test.npz')['y']
known=(y>=0).all(1)
pred=a[:,1:4].astype(int)
met=metrics(pred,y,.5)
res=dict(sha256=cal['sha256'],bytes=len(blob),val_max_error=err,
         legacy_correct=int((p==t).sum()),legacy_n=len(t),legacy_person_fp=int(((p==1)&(t!=1)).sum()),
         matrix=cm.tolist(),n=len(y),fully_labeled=int(known.sum()),exact=int((pred[known]==y[known]).all(1).sum()),
         classes=met,macro_f1=float(np.mean([2*r['tp']/(2*r['tp']+r['fp']+r['fn']) for r in met])),
         multi_predictions=int((pred.sum(1)>1).sum()),median_us=float(np.median(a[:,-1])),
         p95_us=float(np.percentile(a[:,-1],95)),peak_kib=rss)
print(res)
Path('results31.json').write_text(json.dumps(res,indent=2)+'\n')
Path('predictions31.json').write_text(json.dumps(dict(legacy=p.tolist(),presence=pred.tolist(),truth=y.tolist()),separators=(',',':'))+'\n')
