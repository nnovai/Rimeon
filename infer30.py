"""Run one or more photos through the native 0.30 model."""
import argparse, json, subprocess
from pathlib import Path
import cv2
import numpy as np
from tools.labels import CLASSES

root=Path(__file__).resolve().parent
def infer(paths,mode):
    cmd=[str(root/'photo30'),str(root/'29.bin'),str(root/'head30.bin'),mode]
    if mode=="legacy":cmd=[str(root/"photo29"),str(root/"29.bin"),"--on"]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as p:
        try:
            for path in paths:
                im=cv2.imdecode(np.frombuffer(Path(path).read_bytes(),'u1'),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
                if im is None:raise ValueError(f'Cannot decode {path}')
                p.stdin.write(cv2.resize(im,(96,96),interpolation=cv2.INTER_AREA).tobytes())
                if mode=="legacy":
                    p.stdin.write(cv2.resize(im,(192,192),interpolation=cv2.INTER_AREA).tobytes())
                p.stdin.flush()
                fields=p.stdout.readline().split()
                if mode=="legacy" and len(fields)==10:
                    label=int(fields[0])
                    yield {'path':str(path),'labels':[CLASSES[label-1]] if label else [],
                           'scores':dict(zip(('background',)+CLASSES,map(float,fields[3:7])))}
                    continue
                if len(fields)!=16:raise RuntimeError('Check model files and build30.sh')
                row={'path':str(path),'labels':[],'scores':{},'cells':{}}
                for i,name in enumerate(CLASSES):
                    score,yes,x,y,n=fields[1+i*5:6+i*5]
                    if int(yes):row['labels'].append(name)
                    row['scores'][name]=round(float(score),6)
                    row['cells'][name]=[int(x),int(y),int(n)]
                yield row
        finally:p.stdin.close()
        if p.wait():raise RuntimeError('inference failed')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--mode',choices=['coarse','dual','legacy'],default='dual')
    ap.add_argument('photos',nargs='+')
    args=ap.parse_args()
    for row in infer(args.photos,args.mode):print(json.dumps(row,ensure_ascii=False))
