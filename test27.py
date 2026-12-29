"""Assertions for the bundled model, split ledger and previously measured results."""
import hashlib
import json
from pathlib import Path
from collections import Counter
from weights27 import decode


def read(name):
    return json.loads(Path(name+'.json').read_text())


def main():
    old, new = read('data'), read('manifest27')
    assert len({r[1] for r in old+new})==len(old+new)
    assert len({r[0] for r in new})==len(new)
    assert Counter(r[3] for r in new)=={'train':3082,'val':378,'test':1107}
    assert Counter(r[2] for r in old+new if r[3] in (0,'train'))=={0:1449,1:1383,2:705,3:400}
    log = read('train27')
    assert [e['epoch'] for e in log]==list(range(11))
    for e in log:
        assert abs(e['score']-(e['old'][0]+3*e['voc'][0])/4)<1.e-6
    weights = decode()
    assert weights!=Path('24.bin').read_bytes()
    if Path('27.bin').exists():
        assert weights==Path('27.bin').read_bytes()
    scores = read('scores27')
    assert scores['truth']==[r[2] for r in old+new if r[3] in (3,'test')]
    for model in ['24','27']:
        for mode in ['fast','detail']:
            pred = scores[model+'_'+mode]
            assert len(pred)==1301 and set(pred)==set(range(4))
    whole = read('whole27')
    test = {r[0]:r[2] for r in new if r[3]=='test'}
    assert len({r[0] for r in whole})==len(whole)
    assert all(test[k]==y and a in range(4) and b in range(4) for k,y,a,b in whole)
    print('OK. SHA-256',hashlib.sha256(weights).hexdigest())


if __name__=='__main__':
    main()
