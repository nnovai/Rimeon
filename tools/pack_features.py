"""Convert a VOC manifest + matching frozen backbone NPZs into train_head input.
Each per-image file named <id>.npz contains f6 (6,6,C6) and f12 (12,12,C12).
Feature maps must preserve the annotated image geometry; do not center-crop.
"""
import argparse,json
from pathlib import Path
import numpy as np
from labels import targets
from train_head import load

def pack(manifest,features,output):
    rows=json.loads(Path(manifest).read_text());features=Path(features)
    if not rows:raise ValueError('empty manifest')
    data={k:[] for k in ('ids','y','y6','y12','f6','f12')}
    for row in rows:
        id=row['id']
        if Path(id).name!=id:raise ValueError('invalid image ID')
        data['ids'].append(row['sha256'])
        with np.load(features/(id+'.npz'),allow_pickle=False) as m:
            for size in (6,12):
                label,presence=targets(row['objects'],size)
                data[f'y{size}'].append(label)
                data[f'f{size}'].append(m[f'f{size}'].astype(np.float32))
        data['y'].append(presence)
    np.savez_compressed(output,**{k:np.array(v) for k,v in data.items()})
    load(output)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('manifest');p.add_argument('features');p.add_argument('output')
    a=p.parse_args();pack(a.manifest,a.features,a.output)
