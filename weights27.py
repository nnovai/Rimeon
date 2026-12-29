"""Losslessly convert between the portable text checkpoint and native file."""
from pathlib import Path
import numpy as np
import sys


def decode():
    values = np.loadtxt('weights27.txt',dtype='<f4').ravel()
    if len(values) != 116980 or not np.isfinite(values).all():
        raise ValueError('Invalid weight count or nonfinite values')
    return b'RIM24F32' + values.tobytes()


if __name__=='__main__':
    target = Path('27.bin')
    if sys.argv[1:] == ['--save']:
        raw = target.read_bytes()
        np.savetxt('weights27.txt',np.frombuffer(raw[8:],'<f4').reshape(-1,10),fmt='%.9g')
        assert decode()==raw
    elif not sys.argv[1:]:
        target.write_bytes(decode())
    else:
        raise SystemExit('python weights27.py [--save]')
