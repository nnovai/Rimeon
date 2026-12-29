"""Cache the last 7x7 maps from the 0.31 encoder before conv5."""
import torch,numpy as np
from net31 import Net,images
from pathlib import Path
torch.set_num_threads(6)
d=Path('build32')
net=Net().eval().to(memory_format=torch.channels_last)
net.load_state_dict(torch.load('build31/best.pt',map_location='cpu',weights_only=True))
@torch.no_grad()
def cache(s):
    if s=='voc':
        x=torch.from_numpy(np.memmap(d/'voc.bgr',mode='c',dtype='u1').reshape(-1,224,224,3)).permute(0,3,1,2)
    else:x=images(s)
    with (d/(s+'.f16')).open('wb') as f:
        for a in x.split(48):
            a=(a[:,[2,1,0]]/255.-net.mean)/net.std
            a=net.pool(net.conv1(a.contiguous(memory_format=torch.channels_last)))
            net.stage4(net.stage3(net.stage2(a))).half().numpy().tofile(f)
    print(s,len(x),flush=True)
if __name__=='__main__':
    import sys
    for s in sys.argv[1:]:cache(s)
