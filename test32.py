"""Audit released predictions, check CLI and reject broken model/input files."""
import json,hashlib,subprocess
import numpy as np
from pathlib import Path
from infer32 import infer
from tools.train_head import metrics
def read(f):return json.loads(Path(f).read_text())
r=read('results32.json')
b=Path('32.bin').read_bytes()
assert len(b)==r['bytes']<500000 and hashlib.sha256(b).hexdigest()==r['sha256']
assert r['val_max_error']<1e-4
pred=read('predictions32.json')
p=np.array(pred['legacy']);t=np.array([a[2] for a in read('eval28.json')['whole']])
assert len(p)==876 and (p==t).sum()==r['legacy_correct']
assert np.bincount(4*t+p,minlength=16).reshape(4,4).tolist()==r['matrix']
assert ((p==1)&(t!=1)).sum()==r['legacy_person_fp']
y=np.array(pred['truth']);q=np.array(pred['presence'])
assert q.shape==y.shape==(4784,3)
assert metrics(q,y,.5)==r['classes']
assert (q==y).all(1).sum()==r['exact']
photos=['park.png','walker.png','car.png','bike.png']
rows=list(infer(photos))
assert [a['label'] for a in rows]==['background','person','car','bicycle']
for name,raw in [('32.bin',b'short'),('32.json',b'')]:
    assert subprocess.run(['./photo32',name],input=raw,capture_output=True).returncode!=0
for a,b in zip(rows,infer(photos,True)):
    assert a["label"]==b["label"]
    for c,g in b["maps"].items():
        x,y=b["focus"][c]
        assert np.shape(g)==(7,7) and g[y][x]==np.max(g)
hits=0
for (_,_,c,boxes),peaks in zip(read("eval28.json")["whole"],pred["peaks"]):
    if not c:continue
    pos=peaks[c-1];x,y=(pos%7+.5)/7,(pos//7+.5)/7
    hits+=any(l<=x<=r and u<=y<=b for cls,l,u,r,b in boxes if cls==c)
assert hits==r["focus_hits"]
print('PASS 0.32')
