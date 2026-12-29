"""Match source bytes against the 0.30 ledger and prepare 224px BGR."""
import sys,hashlib,tarfile
from pathlib import Path
import numpy as np
import cv2
cv2.setNumThreads(1)
D=Path('build31')
D.mkdir(exist_ok=True)
for archive,splits in [('train',['train','val']),('test',['test'])]:
    if archive not in sys.argv[1:]:continue
    with tarfile.open('../'+archive+'.tar','r:') as tar:
        files={Path(m.name).stem:m for m in tar if m.name.endswith('.jpg')}
        for s in splits:
            with np.load('build/'+s+'.npz') as d,(D/(s+'.bgr')).open('wb') as f:
                for key,h in zip(d['keys'],d['ids']):
                    raw=tar.extractfile(files[key]).read()
                    assert hashlib.sha256(raw).hexdigest()==h
                    im=cv2.imdecode(np.frombuffer(raw,'u1'),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
                    f.write(cv2.resize(im,(224,224),interpolation=cv2.INTER_AREA))
            print(s,flush=True)
