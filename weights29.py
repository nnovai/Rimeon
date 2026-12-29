from pathlib import Path
import numpy as np
import json,hashlib

def decode():
    v=np.loadtxt('weights29.txt',dtype='<f4').ravel()
    assert len(v)==117183 and np.isfinite(v).all()
    data=b'RIM29F32'+v.tobytes()
    cal=json.loads(Path('calibration29.json').read_text())
    assert hashlib.sha256(data).hexdigest()==cal['sha256']
    return data

if __name__=='__main__':Path('29.bin').write_bytes(decode())
