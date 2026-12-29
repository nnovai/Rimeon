"""Numerical validation using synthetic feature maps ONLY; not a camera benchmark."""
import csv, json, os, struct, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parent))
from labels import targets, voc_objects, CLASSES
from pack_features import pack
from train_head import fit,predict,tune,export,split_check,metrics,load

ROOT=Path(__file__).resolve().parents[1]
BUILD=ROOT/'build'/'synthetic';BUILD.mkdir(parents=True,exist_ok=True)
def make_set(n,seed):
    rng=np.random.default_rng(seed)
    channels={6:64,12:48}
    d={'ids':np.array([f'synthetic-{seed}-{i}' for i in range(n)]),'y':[]}
    for s in channels:d[f'f{s}']=[];d[f'y{s}']=[]
    for i in range(n):
        objs=[]
        for c,name in enumerate(CLASSES):
            if (i%(2**(c+1)))>=2**c:
                x,y=rng.uniform(.08,.72,2)
                w,h=rng.uniform(.05,.2,2)
                objs.append(dict(class_=name,box=[x,y,x+w,y+h]))
        objs=[{'class':o['class_'],'box':o['box']} for o in objs]
        d['y'].append(targets(objs,6)[1])
        for s,ch in channels.items():
            y,_=targets(objs,s);f=rng.normal(0,.25,(s,s,ch)).astype(np.float32)
            # Hand-constructed feature signal, NOT a learned image encoder.
            f[:,:,:3]+=y.astype(np.float32)*2.5
            d[f'f{s}'].append(f);d[f'y{s}'].append(y)
    return {k:np.array(v) for k,v in d.items()}

def main():
    # XML semantics, including overlap and tiny/difficult targets.
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'tiny.xml'
        p.write_text('<annotation><size><width>100</width><height>100</height></size><object><name>person</name><difficult>0</difficult><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>2</xmax><ymax>2</ymax></bndbox></object><object><name>bicycle</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>2</xmax><ymax>2</ymax></bndbox></object><object><name>car</name><difficult>1</difficult><bndbox><xmin>50</xmin><ymin>50</ymin><xmax>80</xmax><ymax>80</ymax></bndbox></object></annotation>')
        obj=voc_objects(p)
        for s in [6,12]:
            y,g=targets(obj,s)
            assert list(g)==[1,-1,1] and (y[0,0]==[1,0,1]).all() and (y[:,:,1]==-1).any()
        base=Path(tmp);(base/'f').mkdir()
        np.savez(base/'f'/'a.npz',f6=np.zeros((6,6,2)),f12=np.zeros((12,12,3)))
        (base/'manifest.json').write_text(json.dumps([{'id':'a','sha256':'a'*64,'objects':obj}]))
        pack(base/'manifest.json',base/'f',base/'packed.npz')
        assert load(base/'packed.npz')['y'].tolist()==[[1,-1,1]]
    tr,va,te=[make_set(n,seed) for n,seed in [(96,31),(48,32),(64,33)]]
    split_check(tr,va,te)
    try:split_check(tr,tr)
    except ValueError:pass
    else:raise AssertionError('overlap accepted')
    for name,d in [('train',tr),('validation',va),('test',te)]:
        np.savez_compressed(BUILD/f'{name}.npz',**d);load(BUILD/f'{name}.npz')
    heads={s:fit(tr[f'f{s}'],tr[f'y{s}'],16,30+s) for s in (6,12)}
    thresholds={m:tune(predict(va,heads,m),va['y']) for m in ('coarse','dual')}
    export(BUILD/'synthetic-head.bin',heads,thresholds)
    with open(BUILD/'features.bin','wb') as file:
        file.write(struct.pack('<I',len(te['ids'])))
        for a,b in zip(te['f6'],te['f12']):
            file.write(a.astype('<f4').tobytes());file.write(b.astype('<f4').tobytes())
    exe=BUILD/'check30'
    subprocess.run(['g++','-std=c++17','-O3','-Wall','-Wextra',str(ROOT/'src/check.cpp'),'-o',str(exe)],check=True)
    result={'status':'synthetic feature-map module tests only','tests':['VOC overlapping, tiny and difficult targets','distinct split IDs','feature shape and labels','Python/C++ probabilities and presence parity','truncated weight file rejection','manifest + feature packing preserves overlapping classes'],'samples':len(te['ids']),'channels6':64,'channels12':48,'head_bytes':(BUILD/'synthetic-head.bin').stat().st_size,'modes':{}}
    for mode in ('coarse','dual'):
        timings=[];rss=[]
        for _ in range(5):
            r=subprocess.run([str(exe),str(BUILD/'synthetic-head.bin'),str(BUILD/'features.bin'),mode,'300'],capture_output=True,text=True,check=True)
            stats=json.loads(r.stderr);timings.append(stats['head_us']);rss.append(stats['peak_rss_kib'])
            raw=np.loadtxt(r.stdout.splitlines(),delimiter=',').reshape(len(te['ids']),3,5)
            py=predict(te,heads,mode)
            diff=float(np.max(np.abs(raw[:,:,0]-py)))
            assert diff<1e-5
            assert np.array_equal(raw[:,:,1].astype(bool),py>=thresholds[mode]),'presence parity'
        result['modes'][mode]={'median_head_us':float(np.median(timings)),'head_us_trials':timings,'median_process_peak_rss_kib':int(np.median(rss)),'max_score_difference':diff,'decisions_equal':int(py.size),'synthetic_metrics':metrics(py,te['y'],thresholds[mode])}
    (BUILD/'broken.bin').write_bytes(b'RM30')
    assert subprocess.run([str(exe),str(BUILD/'broken.bin'),str(BUILD/'features.bin'),'dual'],capture_output=True).returncode!=0
    (BUILD/'results.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    print('PASS: six module checks (synthetic inputs)')
if __name__=='__main__':main()
