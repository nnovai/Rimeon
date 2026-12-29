"""Single-label and independent class presence predictions from the same 0.31 file."""
import argparse,hashlib,json,subprocess
from pathlib import Path
import numpy as np
import cv2
root=Path(__file__).resolve().parent
classes=['background','person','car','bicycle']
def infer(paths):
    blob=root/'31.bin'
    cal=json.loads((root/'31.json').read_text())
    if hashlib.sha256(blob.read_bytes()).hexdigest()!=cal['sha256']:raise ValueError('model checksum mismatch')
    with subprocess.Popen([str(root/'photo31'),str(blob)],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as p:
        try:
            for path in paths:
                im=cv2.imdecode(np.frombuffer(Path(path).read_bytes(),'u1'),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
                if im is None:raise ValueError('bad image: '+str(path))
                p.stdin.write(cv2.resize(im,(224,224),interpolation=cv2.INTER_AREA).tobytes())
                p.stdin.flush()
                fields=p.stdout.readline().split()
                if len(fields)!=12:raise RuntimeError('native output missing')
                yield dict(path=str(path),label=classes[int(fields[0])],
                           presence=[c for c,v in zip(classes[1:],fields[1:4]) if int(v)],
                           scores=dict(zip(classes[1:],(1/(1+np.exp(-np.array(fields[8:11],float)))).round(5).tolist())))
        finally:p.stdin.close()
        if p.wait():raise RuntimeError('native inference failed')
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('photos',nargs='+')
    for row in infer(a.parse_args().photos):print(json.dumps(row,ensure_ascii=False))
