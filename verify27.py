"""Replay the 1,107-region fast CNN test with only the VOC 2007 test archive."""
from pathlib import Path
import tarfile
import hashlib
import tempfile
import subprocess
import cv2 as cv
import numpy as np
from weights27 import decode
from test27 import read

def replay():
    cv.setNumThreads(1)
    frames = bytearray()
    with tarfile.open('../data27/voc07test.tar','r:') as tar:
        items = {m.name:m for m in tar if m.isfile()}
        for idx,h,y,split,box in read('manifest27'):
            if split!='test':
                continue
            data = tar.extractfile(items['VOCdevkit/VOC2007/JPEGImages/'+idx+'.jpg']).read()
            assert hashlib.sha256(data).hexdigest()==h
            x,a,r,b = box
            im = cv.imdecode(np.frombuffer(data,'u1'),1)
            frames.extend(cv.resize(im[a:b,x:r],(96,96),interpolation=cv.INTER_AREA).tobytes())
    assert len(frames)==1107*27648
    return frames


def verify(frames):
    scores = read('scores27')
    with tempfile.TemporaryDirectory() as name:
        d = Path(name)
        subprocess.run(['g++','-O3','-ffast-math','-march=native','-std=c++17',
                        'rimeon.cpp','-o',str(d/'run')],check=True)
        for v,checkpoint in [('24',Path('24.bin').read_bytes()),('27',decode())]:
            w = d/'weights'
            w.write_bytes(checkpoint)
            output = subprocess.check_output([str(d/'run'),str(w)],input=frames)
            pred = [int(r.split()[0]) for r in output.splitlines()]
            print(v, sum(x==y for x,y in zip(pred,scores['truth'][194:])),len(pred))
            assert pred==scores[v+'_fast'][194:], 'Predictions differ from recorded results'


if __name__=='__main__':
    verify(replay())
