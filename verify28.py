"""Replay 876 uncropped test images with just the public VOC2007 test archive."""
import tarfile, hashlib
from pathlib import Path
from bench28 import D, read, compile_engine, run
import cv2 as cv
import numpy as np

def verify():
    labels=read('eval28.json')['whole']
    expected=read('results28.json')['tests']['whole']
    frames=bytearray()
    with tarfile.open('../data27/voc07test.tar','r:') as tar:
        items={m.name:m for m in tar if m.isfile()}
        for key,digest,label,boxes in labels:
            member='VOCdevkit/VOC2007/JPEGImages/'+key.split('/')[1]+'.jpg'
            data=tar.extractfile(items[member]).read()
            assert hashlib.sha256(data).hexdigest()==digest
            im=cv.imdecode(np.frombuffer(data,'u1'),cv.IMREAD_COLOR|cv.IMREAD_IGNORE_ORIENTATION)
            frames.extend(cv.resize(im,(96,96),interpolation=cv.INTER_AREA).tobytes())
    assert hashlib.sha256(frames).hexdigest()==expected['digest']
    compile_engine()
    for version in ('27','28','uniform'):
        out,_=run('27' if version=='27' else '28',frames,version=='uniform')
        assert out[:,0].tolist()==expected[version]
        if version=='28':assert out[:,1].tolist()==expected['peak']
        print(version,len(labels),'verified predictions')

if __name__=='__main__':verify()
