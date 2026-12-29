"""Construct photo-level splits for Rimeon 0.27 without extracting any tar paths."""
from pathlib import Path
import hashlib
import json
import tarfile
import xml.etree.ElementTree as ET
from collections import Counter
import cv2 as cv
import numpy as np

ROOT = Path('../data27')
LABELS = ('background', 'person', 'car', 'bicycle')
cv.setNumThreads(1)


def box_label(xml):
    root = ET.fromstring(xml)
    w, h = [int(root.findtext('size/'+k)) for k in ['width','height']]
    options, present = [], False
    for obj in root.findall('object'):
        name = obj.findtext('name')
        if name not in LABELS[1:]:
            continue
        present = True
        x,y,r,b = [int(obj.findtext('bndbox/'+k)) for k in ('xmin','ymin','xmax','ymax')]
        x -= 1
        y -= 1
        area = (r-x)*(b-y)
        if obj.findtext('difficult') == '1' or area < .025*w*h or min(r-x,b-y)<32:
            continue
        # One region per source. Include a margin and favor the rarer vehicle
        # class when the person and vehicle overlap (e.g. a cyclist).
        dx,dy = (r-x)*.17, (b-y)*.17
        crop = [max(0,round(x-dx)),max(0,round(y-dy)),min(w,round(r+dx)),min(h,round(b+dy))]
        options.append((area*(1 if name=='person' else 2), LABELS.index(name), crop))
    if present and not options:
        return None
    _,label,box = max(options) if options else (0,0,[0,0,w,h])
    return root.findtext('source/flickrid'), label, box


def sources(file):
    with tarfile.open(ROOT/file, 'r:') as tar:
        members = {m.name:m for m in tar if m.isfile()}
        for name in sorted(members):
            if not name.endswith('.xml') or '/Annotations/' not in name:
                continue
            obj = box_label(tar.extractfile(members[name]).read())
            if obj is None:
                continue
            jpg = name.replace('Annotations/', 'JPEGImages/')[:-4]+'.jpg'
            yield Path(jpg).stem, obj, tar.extractfile(members[jpg]).read()


def signature(im):
    a = cv.resize(cv.cvtColor(im,cv.COLOR_BGR2GRAY), (9,8), interpolation=cv.INTER_AREA)
    return int.from_bytes(np.packbits(a[:,1:]>a[:,:-1]).tobytes(),'little')


class Screen:
    def __init__(self):
        self.ids = set()
        self.sha = set()
        self.bits = np.empty(50000, np.uint64)
        self.n = 0

    def add(self, h, images, fid=None, original=False):
        sig = [signature(im) for im in images]
        if not original:
            if h in self.sha or (fid and fid in self.ids):
                return False
            for s in sig:
                if np.any(np.bitwise_count(self.bits[:self.n] ^ np.uint64(s)) <= 5):
                    return False
        self.sha.add(h)
        if fid:
            self.ids.add(fid)
        for im,s in zip(images,sig):
            self.bits[self.n:self.n+2] = [s,signature(cv.flip(im,1))]
            self.n += 2
        return True


def main():
    screen = Screen()
    for p,h,y,t in json.loads(Path('data.json').read_text()):
        data = (Path('..')/p).read_bytes()
        assert hashlib.sha256(data).hexdigest()==h
        screen.add(h,[cv.imdecode(np.frombuffer(data,'u1'),1)],original=True)
    manifest = []
    for arch in ['voc07full.tar','voc07test.tar']:
        counts = Counter()
        for idx,(fid,y,box),raw in sources(arch):
            split = 'test' if arch=='voc07test.tar' else ('val' if int(idx)%10==0 else 'train')
            if counts[split,y] >= {'train':1200, 'val':150, 'test':300}[split]:
                continue
            h = hashlib.sha256(raw).hexdigest()
            im = cv.imdecode(np.frombuffer(raw, 'u1'),1)
            x,a,r,b = box
            region = im[a:b,x:r]
            if not screen.add(h,[im,region],fid):
                continue
            counts[split,y] += 1
            resized = cv.resize(region,(96,96),interpolation=cv.INTER_AREA)
            path = ROOT / (idx+'.bgr')
            path.write_bytes(resized.tobytes())
            manifest.append([idx,h,y,split,box])
        print(arch, counts,flush=True)
        (ROOT/'manifest.json').write_text(json.dumps(manifest))


if __name__=='__main__':
    main()
