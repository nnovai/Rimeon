"""Prepare VOC 2007 without extracting untrusted archive paths."""
import hashlib, io, json, subprocess, tarfile
from pathlib import Path
import numpy as np
import cv2
from tools.labels import targets, voc_objects

D=Path('build')
D.mkdir(exist_ok=True)
cv2.setNumThreads(1)
old=json.loads(Path('manifest28.json').read_text())
seen={r[1]:r[3] for r in old}
groups={k:[] for k in ['test','val','train']}
known=set()
for archive in ['test','train']:
    with tarfile.open('../'+archive+'.tar','r:') as t:
        members={Path(m.name).stem:m for m in t if m.name.endswith('.xml')}
        for m in t.getmembers():
            if not m.name.endswith('.jpg'):continue
            key=Path(m.name).stem
            split='test' if archive=='test' else ('val' if int(key)%10==0 else 'train')
            raw=t.extractfile(m).read()
            h=hashlib.sha256(raw).hexdigest()
            if h in known or seen.get(h,split)!=split: continue
            known.add(h)
            im=cv2.imdecode(np.frombuffer(raw,'u1'),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
            def resize(n):return cv2.resize(im,(n,n),interpolation=cv2.INTER_AREA)
            thumb=cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(9,8),interpolation=cv2.INTER_AREA)
            dh=int.from_bytes(np.packbits(thumb[:,1:]>thumb[:,:-1]).tobytes(),'big')
            objs=voc_objects(io.BytesIO(t.extractfile(members[key]).read()))
            groups[split].append((key,h,dh,objs,resize(96),resize(192) if archive=='test' else None))
prior=[]
for split,rows in groups.items():
    rows=sorted(r for r in rows if not any((r[2]^d).bit_count()<=4 for d in prior))
    prior.extend(r[2] for r in rows)
    print(split,len(rows),flush=True)
    data={'ids':np.array([r[1] for r in rows]),'keys':np.array([r[0] for r in rows])}
    for s in [6,12]:
        local,y=zip(*(targets(r[3],s) for r in rows))
        data['y'+str(s)]=np.stack(local)
        data['y']=np.stack(y)
    path=D/(split+'.bgr')
    with path.open('wb') as f:
        for r in rows:f.write(r[4])
    if split=='test':
        with (D/'test.pair').open('wb') as f:
            for r in rows:f.write(r[4]);f.write(r[5])
    with path.open('rb') as f,(D/'maps').open('wb') as out:
        subprocess.run(['./photo30','29.bin','-','features'],stdin=f,stdout=out,check=True)
    maps=np.fromfile(D/'maps','<f4').reshape(len(rows),-1)
    data['f6']=maps[:,:4608].reshape(-1,6,6,128)
    data['f12']=maps[:,4608:].reshape(-1,12,12,48)
    np.savez(D/(split+'.npz'),**data)
    (D/(split+'.json')).write_text(json.dumps([[r[0],r[1]] for r in rows]))
