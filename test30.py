"""Offline smoke and consistency tests. Run after sh build30.sh."""
import json,subprocess,hashlib
from pathlib import Path
from infer30 import infer

res=json.loads(Path('results30.json').read_text())
for file in ['29.bin','head30.bin']:
    assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==res['files'][file]
assert sum(Path(f).stat().st_size for f in ('29.bin','head30.bin'))<500000
for mode in ('dual','coarse'):
    assert res[mode]['max_error']<1e-5
    for m in res[mode]['classes']:
        assert sum(m[k] for k in ('tp','tn','fp','fn'))<=res['n']
    paths=['park.png','car.png','bike.png','walker.png','car.png']
    rows=list(infer(paths,mode))
    assert len(rows)==5 and rows[1]==rows[-1]
    for row in rows:
        assert all(0<=s<=1 for s in row['scores'].values())
        for x,y,n in row['cells'].values():
            assert n in ([6] if mode=='coarse' else [6,12]) and 0<=x<n and 0<=y<n
for weights,data in [('head30.bin',b'short'),('29.bin',b'')]:
    assert subprocess.run(['./photo30','29.bin',weights,'dual'],input=data,capture_output=True).returncode
print('PASS offline 0.30')
