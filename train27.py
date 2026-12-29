"""Fine-tune the small photo CNN. No test examples or auxiliary models used."""
import json
from pathlib import Path
from time import monotonic
import numpy as np
import torch
from torch.nn import functional as F
from core import load, getdata, tensor, predict
from data27 import ROOT

torch.set_num_threads(1)


def voc(split):
    rows = [r for r in json.loads((ROOT/'manifest.json').read_text()) if r[3] == split]
    return tensor([np.fromfile(ROOT/(r[0]+'.bgr'), 'u1').reshape(96,96,3) for r in rows]), torch.tensor([r[2] for r in rows])


def augment(u):
    n = len(u)
    theta = torch.eye(2,3).repeat(n,1,1)
    theta[:,0,0] = torch.randint(2,(n,))*2-1
    theta[:,:,:2] *= .78 + .27*torch.rand(n,1,1)
    theta[:,:,2] = torch.rand(n,2)*.2-.1
    u = F.grid_sample(u, F.affine_grid(theta,u.size(),align_corners=False),
                      padding_mode='reflection',align_corners=False)
    u = u * (.83+.34*torch.rand(n,1,1,1)) + torch.rand(n,1,1,1)*.36-.18
    # Occlude a small random patch on a subset of photos.
    for k in torch.where(torch.rand(n)<.18)[0]:
        x,y = torch.randint(0,74,(2,)).tolist()
        u[k,:,y:y+22,x:x+22] = u[k].mean()
    return u.clamp_(-1,1).contiguous(memory_format=torch.channels_last)


def validate(m, data):
    x,y = data
    p = np.concatenate([predict(m,t) for t in x.split(48)])
    loss = -np.log(p[np.arange(len(y)),y.numpy()]+1.e-8)
    return [float(np.mean(loss)),float(np.mean(p.argmax(1)==y.numpy()))]


def export(m):
    with open('27.bin','wb') as out, torch.no_grad():
        out.write(b'RIM24F32')
        for i in range(0,24,3):
            c = torch.nn.utils.fusion.fuse_conv_bn_eval(m[i],m[i+1])
            c.weight.permute(2,3,1,0).contiguous().numpy().tofile(out)
            c.bias.numpy().tofile(out)
        m[-1].weight.numpy().tofile(out)
        m[-1].bias.numpy().tofile(out)


def train():
    torch.manual_seed(27)
    m = load('23')
    base = getdata('data.json',0)
    new = voc('train')
    x,y = [torch.cat(pair) for pair in zip(base,new)]
    old_val, new_val = getdata('data.json',1),voc('val')
    print('train',len(y),'classes',torch.bincount(y),'validation',len(old_val[1]),len(new_val[1]),flush=True)
    opt = torch.optim.AdamW(m.parameters(),lr=.0008)
    epochs = 10
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    best = float('inf')
    log = []
    weight = (torch.bincount(y).float().mean()/torch.bincount(y)).sqrt()
    for ep in range(epochs+1):
        start = monotonic()
        if ep:
            m.train()
            for ix in torch.randperm(len(y)).split(64):
                loss = F.cross_entropy(m(augment(x[ix])),y[ix],weight=weight,label_smoothing=.025)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sched.step()
        old, fresh = validate(m,old_val),validate(m,new_val)
        score = old[0]*.25 + fresh[0]*.75
        if score < best:
            best = score
            export(m)
        log.append(dict(epoch=ep,old=old,voc=fresh,score=score,seconds=monotonic()-start))
        print(log[-1],flush=True)
        Path('train27.json').write_text(json.dumps(log,indent=2)+'\n')


if __name__=='__main__':
    train()
