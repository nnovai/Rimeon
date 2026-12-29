"""Measure the locked photo splits. Does not select a checkpoint."""
from pathlib import Path
import hashlib
import json
import io
import subprocess
import tempfile
import numpy as np
import cv2 as cv
from data27 import ROOT


def images():
    x, y = [], []
    for p, h, label, split in json.loads(Path('data.json').read_text()):
        if split != 3:
            continue
        raw = (Path('..')/p).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == h
        a = cv.imdecode(np.frombuffer(raw,'u1'),1)
        x.append(cv.resize(a,(96,96),interpolation=cv.INTER_AREA).tobytes())
        y.append(label)
    assert len(y)==194
    for idx, _, label, split, _ in json.loads((ROOT/'manifest.json').read_text()):
        if split=='test':
            x.append((ROOT/(idx+'.bgr')).read_bytes())
            y.append(label)
    assert len(y)==1301 and all(len(r)==27648 for r in x)
    return b''.join(x),np.array(y)


def auxiliary(d, data):
    from pack_detail import build_detail
    _, weights = build_detail(d)
    (d/'aux.bin').write_bytes(weights)
    subprocess.run(['g++','-O3','-std=c++17','-march=native','-ffast-math',
                    '-I',str(d),'aux27.cpp','-o',str(d/'aux')],check=True)
    logits = np.frombuffer(subprocess.check_output([str(d/'aux'),str(d/'aux.bin')],
                            input=data),'<f4').reshape(-1,4)
    probs = np.exp(logits-logits.max(1,keepdims=True))
    return probs/probs.sum(1,keepdims=True)


def run(cache=None):
    data,y = images()
    with tempfile.TemporaryDirectory() as name:
        d = Path(name)
        if cache is None:
            aux = auxiliary(d,data)
        else:
            # Optional raw output from aux27.cpp for the same images() byte stream.
            logits = np.fromfile(cache,'<f4').reshape(len(y),4)
            probs = np.exp(logits-logits.max(1,keepdims=True))
            aux = probs/probs.sum(1,keepdims=True)
        subprocess.run(['g++','-O3','-std=c++17','-march=native','-ffast-math',
                        '-mprefer-vector-width=512','rimeon.cpp','-o',str(d/'fast')],check=True)
        results = dict(truth=y.tolist())
        for version in ['24','27']:
            raw = subprocess.check_output([str(d/'fast'),version+'.bin'],input=data)
            p = np.loadtxt(io.BytesIO(raw))[:,3:]
            for mode, prob in [('fast',p),('detail',(p+2*aux)/3)]:
                key = version+'_'+mode
                pred=prob.argmax(1)
                results[key] = pred.tolist()
                for s in [slice(None,194),slice(194,None)]:
                    cm=np.bincount(4*y[s]+pred[s],minlength=16).reshape(4,4)
                    print(key,cm.trace(),cm.sum(),cm.tolist())
    Path('scores27.json').write_text(json.dumps(results)+'\n')


if __name__=='__main__':
    run()
