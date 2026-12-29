"""Portable text checkpoint and lossless native model conversion."""
from pathlib import Path
import numpy as np
import hashlib,json,sys

def decode():
    w=np.loadtxt('weights28.txt',dtype='<f4').ravel()
    if len(w)!=117045 or not np.isfinite(w).all():raise ValueError('Bad model')
    blob=b'RIM28F32'+w.tobytes()
    log=json.loads(Path('train28.json').read_text())
    best=min(log[1:],key=lambda e:e['score'])
    if hashlib.sha256(blob).hexdigest()!=best['saved_sha256']:
        raise ValueError('Checkpoint and validation record differ')
    return blob

if __name__=='__main__':
    p=Path('28.bin')
    if sys.argv[1:]==['--save']:
        b=p.read_bytes()
        np.savetxt('weights28.txt',np.frombuffer(b[8:],'<f4').reshape(-1,15),fmt='%.9g')
        assert decode()==b
    else:p.write_bytes(decode())
