"""Verify the native implementation and score one pass over the unchanged test set."""
import numpy as np,json,subprocess,hashlib
from pathlib import Path
from tools.train_head import metrics
def read(name):return json.loads(Path(name).read_text())
cal=read('32.json')
blob=Path('32.bin').read_bytes()
assert len(blob)==cal['bytes']<500000 and hashlib.sha256(blob).hexdigest()==cal['sha256']
def run(s,maps=False):
    with open('build31/'+s+'.bgr','rb') as f:
        p=subprocess.run(['/usr/bin/time','-f','%M','./photo32','32.bin']+(['--maps'] if maps else []),stdin=f,capture_output=True,check=True)
    return np.loadtxt(p.stdout.splitlines()),int(p.stderr)
v,_=run('val',True)
d=np.load('build32/val.npz')
z=d['z']
err=max(float(np.abs(v[:,4:11]-z).max()),float(np.abs(v[:,14:-1]-d['h']).max()))
assert err<.0002 and np.array_equal(v[:,0],z[:,:4].argmax(1))
assert np.array_equal(v[:,1:4],z[:,4:]>=cal['thresholds'])
assert np.array_equal(v[:,11:14],d['h'].reshape(-1,49,3).argmax(1))
print('parity',err,flush=True)
ids=[np.load('build/'+s+'.npz')['ids'].tolist() for s in ('train','val','test')]
ids.append(np.load('build32/voc.npz')['ids'].tolist())
assert len(set(sum(ids,[])))==sum(map(len,ids))
old=read('eval28.json')['whole']
idx={h:i for i,h in enumerate(ids[2])}
subset=[idx[r[1]] for r in old]
assert len(set(subset))==876
t=np.array([r[2] for r in old])
a,rss=run('test')
assert a.shape==(4784,15) and np.isfinite(a).all()
p=a[subset,0].astype(int)
cm=np.bincount(4*t+p,minlength=16).reshape(4,4)
y=np.load('build/test.npz')['y']
known=(y>=0).all(1)
pred=a[:,1:4].astype(int)
met=metrics(pred,y,.5)
peaks=a[subset,11:14].astype(int)
hits=center=0
for (_,_,c,boxes),row in zip(old,peaks):
    if not c:continue
    j=row[c-1]
    x,y0=(j%7+.5)/7,(j//7+.5)/7
    hits+=int(any(l<=x<=r and u<=y0<=b for label,l,u,r,b in boxes if label==c))
    center+=int(any(l<=.5<=r and u<=.5<=b for label,l,u,r,b in boxes if label==c))
res=dict(sha256=cal['sha256'],bytes=len(blob),val_max_error=err,
         focus_hits=hits,center_hits=center,focus_n=int((t>0).sum()),
         legacy_correct=int((p==t).sum()),legacy_n=len(t),legacy_person_fp=int(((p==1)&(t!=1)).sum()),
         matrix=cm.tolist(),n=len(y),fully_labeled=int(known.sum()),exact=int((pred[known]==y[known]).all(1).sum()),
         classes=met,macro_f1=float(np.mean([2*r['tp']/(2*r['tp']+r['fp']+r['fn']) for r in met])),
         multi_predictions=int((pred.sum(1)>1).sum()),median_us=float(np.median(a[:,-1])),
         p95_us=float(np.percentile(a[:,-1],95)),peak_kib=rss)
print(res)
Path('results32.json').write_text(json.dumps(res,indent=2)+'\n')
Path('predictions32.json').write_text(json.dumps(dict(legacy=p.tolist(),peaks=peaks.tolist(),presence=pred.tolist(),truth=y.tolist()),separators=(',',':'))+'\n')
