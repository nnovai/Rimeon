"""Build the local side-by-side photo test. No third-party inference model."""
from make_lab import build,b64
import subprocess, tempfile
from pathlib import Path
import weights27,weights28

def make(path):
    html=Path('lab28.template.html').read_text()
    with tempfile.TemporaryDirectory() as d:
        html=html.replace('@@wasm@@',build(Path(d),True))
    for name in ['walker','car','bike','park']:
        raw=subprocess.check_output(['convert',name+'.png','-quality','89','webp:-'])
        html=html.replace('@@'+name+'@@',b64(raw))
    html=html.replace('@@v27@@',b64(weights27.decode()[8:])).replace('@@v28@@',b64(weights28.decode()[8:]))
    html=html.replace('@@license@@',Path('LICENSE').read_text())
    assert '@@' not in html
    Path(path).write_text(html)

if __name__=='__main__':
    import sys
    make(sys.argv[1])
