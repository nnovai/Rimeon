"""Restore the full pretrained pair from tracked text files."""
import base64,hashlib,json
from pathlib import Path
from weights29 import decode

def restore():
    head=base64.b64decode(''.join(Path('weights30.txt').read_text().split()),validate=True)
    if hashlib.sha256(head).hexdigest()!=json.loads(Path('results30.json').read_text())['files']['head30.bin']:
        raise ValueError('head checksum mismatch')
    Path('29.bin').write_bytes(decode())
    Path('head30.bin').write_bytes(head)
if __name__=='__main__':restore()
