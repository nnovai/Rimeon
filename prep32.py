"""Match VOC 2012 sources to the project ledger, excluding near copies of held-out images."""
import xml.etree.ElementTree as ET
import numpy as np,io,tarfile,hashlib,json
from pathlib import Path
from tools.labels import targets,voc_objects
from data27 import box_label,signature
import cv2 as cv
cv.setNumThreads(1)
D=Path('build32')
D.mkdir(exist_ok=True)
old=set()
sig=[]
for s in ['train','val','test']:
    ids=np.load('build/'+s+'.npz')['ids']
    old.update(ids)
    if s!='train':
        for im in np.memmap('build31/'+s+'.bgr',mode='r',dtype='u1').reshape(-1,224,224,3):
            sig.extend([signature(im),signature(cv.flip(im,1))])
sig=np.array(sig,dtype=np.uint64)
wanted={r[0][3:]:r[1] for r in json.loads(Path('manifest28.json').read_text()) if r[4]=='voc12'}
def generate():
    with tarfile.open('../voc12.tar','r:') as tar:
        files={Path(m.name).stem:m for m in tar if m.name.endswith('.xml')}
        for m in tar.getmembers():
            key=Path(m.name).stem
            if key not in wanted or not m.name.endswith('.jpg'):continue
            raw=tar.extractfile(m).read()
            h=hashlib.sha256(raw).hexdigest()
            assert wanted[key]==h
            if h in old:continue
            xml=tar.extractfile(files[key]).read()
            root=ET.fromstring(xml)
            for coord in root.findall("object/bndbox/*"):coord.text=str(round(float(coord.text)))
            main=box_label(ET.tostring(root))
            if main is None:continue
            im=cv.imdecode(np.frombuffer(raw,'u1'),cv.IMREAD_COLOR|cv.IMREAD_IGNORE_ORIENTATION)
            im=cv.resize(im,(224,224),interpolation=cv.INTER_AREA)
            if np.any(np.bitwise_count(sig^np.uint64(signature(im)))<=5):continue
            old.add(h)
            loc,t=targets(voc_objects(io.BytesIO(xml)),7)
            yield h,im,main[1],loc,t
ids=[];ys=[];ts=[];maps=[]
with (D/'voc.bgr').open('wb') as out:
    for h,im,y,loc,t in generate():
        out.write(im);ids.append(h);ys.append(y);maps.append(loc);ts.append(t)
np.savez(D/'voc.npz',ids=ids,y=ys,t=ts,local=maps)
print(len(ids),np.bincount(ys))
