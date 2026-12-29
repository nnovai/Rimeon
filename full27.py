"""Secondary whole-image stress test on a subset of the same VOC test IDs."""
import hashlib
import json
from pathlib import Path
import subprocess
from xml.etree import ElementTree as ET
import tarfile
import cv2 as cv
import numpy as np
from data27 import LABELS, ROOT


def prepare():
    selected = {r[0]:r for r in json.loads(Path('manifest27.json').read_text()) if r[3]=='test'}
    examples = []
    with tarfile.open(ROOT/'voc07test.tar','r:') as tar, (ROOT/'whole.raw').open('wb') as out:
        members = {m.name:m for m in tar if m.isfile()}
        for idx,(_,digest,y,_,box) in selected.items():
            prefix = 'VOCdevkit/VOC2007/'
            root = ET.fromstring(tar.extractfile(members[prefix+'Annotations/'+idx+'.xml']).read())
            objects = root.findall('object')
            labels = {o.findtext('name') for o in objects} & set(LABELS[1:])
            if y and labels!={LABELS[y]}:
                continue
            if not y:
                assert not labels
            raw = tar.extractfile(members[prefix+'JPEGImages/'+idx+'.jpg']).read()
            assert hashlib.sha256(raw).hexdigest()==digest
            im = cv.imdecode(np.frombuffer(raw,'u1'),1)
            cv.resize(im,(96,96),interpolation=cv.INTER_AREA).tofile(out)
            examples.append([idx,y])
    (ROOT/'whole.json').write_text(json.dumps(examples))
    print('whole frame subset',np.bincount([e[1] for e in examples]))


def measure():
    rows = json.loads((ROOT/'whole.json').read_text())
    for model in ('24','27'):
        with (ROOT/'whole.raw').open('rb') as f:
            raw = subprocess.check_output(['./rimeon',model+'.bin'],stdin=f)
        pred = [int(r.split()[0]) for r in raw.splitlines()]
        assert len(pred)==len(rows)
        for r,p in zip(rows,pred):
            r.append(p)
        cm = np.bincount([r[1]*4+p for r,p in zip(rows,pred)],minlength=16).reshape(4,4)
        print(model,cm.trace(),cm.sum(),cm.tolist())
    Path('whole27.json').write_text(json.dumps(rows)+'\n')


if __name__=='__main__':
    prepare()
    measure()
