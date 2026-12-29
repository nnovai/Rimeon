"""One native process per batch. Optional full 7x7 class attention grids."""
import argparse,hashlib,json,subprocess
from pathlib import Path
import numpy as np
import cv2
root=Path(__file__).resolve().parent
classes=['background','person','car','bicycle']
def infer(paths,maps=False):
    blob=root/'32.bin'
    meta=json.loads((root/'32.json').read_text())
    if hashlib.sha256(blob.read_bytes()).hexdigest()!=meta['sha256']:raise ValueError('model checksum mismatch')
    cmd=[str(root/'photo32'),str(blob)]+(['--maps'] if maps else [])
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as p:
        try:
            for path in paths:
                im=cv2.imdecode(np.frombuffer(Path(path).read_bytes(),'u1'),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
                if im is None:raise ValueError('bad image: '+str(path))
                p.stdin.write(cv2.resize(im,(224,224),interpolation=cv2.INTER_AREA).tobytes())
                p.stdin.flush()
                fields=p.stdout.readline().split()
                if len(fields)!=(162 if maps else 15):raise RuntimeError('missing native output')
                row=dict(path=str(path),label=classes[int(fields[0])],
                         presence=[c for c,v in zip(classes[1:],fields[1:4]) if int(v)],
                         scores=dict(zip(classes[1:],(1/(1+np.exp(-np.array(fields[8:11],float)))).round(5).tolist())),
                         focus={c:[int(v)%7,int(v)//7] for c,v in zip(classes[1:],fields[11:14])})
                if maps:
                    heat=1/(1+np.exp(-np.array(fields[14:-1],float).reshape(7,7,3)))
                    row['maps']={c:heat[:,:,i].round(6).tolist() for i,c in enumerate(classes[1:])}
                yield row
        finally:p.stdin.close()
        if p.wait():raise RuntimeError('native inference failed')
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('photos',nargs='+')
    a.add_argument('--maps',action='store_true')
    args=a.parse_args()
    for row in infer(args.photos,args.maps):print(json.dumps(row,ensure_ascii=False))
