"""Transfer the first six 0.27 convolutions. Train two convolutions and two heads."""
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from weights27 import decode

torch.set_num_threads(1)

def initialize():
    v=np.frombuffer(decode()[8:],'<f4').copy()
    layers=[]
    ci=3
    with torch.no_grad():
        for j,co in enumerate((16,16,32,32,48,48,64,64)):
            c=nn.Conv2d(ci,co,3,1 if j%2 else 2,1)
            n=9*ci*co
            c.weight.copy_(torch.from_numpy(v[:n].reshape(3,3,ci,co).transpose(3,2,0,1)))
            c.bias.copy_(torch.from_numpy(v[n:n+co]))
            layers.extend([c,nn.ReLU()])
            v=v[n+co:]
            ci=co
        m=Retina(*layers[12:])
        m.fc.weight.copy_(torch.from_numpy(v[:1024].reshape(4,256)))
        m.fc.bias.copy_(torch.from_numpy(v[1024:]))
    stem=nn.Sequential(*layers[:12]).requires_grad_(False).eval()
    return stem.to(memory_format=torch.channels_last),m.to(memory_format=torch.channels_last)


class Retina(nn.Module):
    def __init__(self,*layers):
        super().__init__()
        self.tail=nn.Sequential(*layers)
        self.eye=nn.Conv2d(64,1,1)
        nn.init.zeros_(self.eye.weight)
        nn.init.zeros_(self.eye.bias)
        self.fc=nn.Linear(256,4)

    def forward(self,x):
        h=self.tail[1](self.tail[0](x))
        z=self.tail[3](self.tail[2](h))
        point=self.eye(h)
        mass=(1+point*.5).clamp(.02,3).square()
        gate=.5+.5*mass/mass.mean((2,3),keepdim=True)
        pooled=F.avg_pool2d(z*gate,3).flatten(1)
        return self.fc(F.dropout(pooled,.18,self.training)),point.flatten(1)

def pack(m):
    blob=decode()
    v=np.frombuffer(blob[8:],'<f4')
    last=(9*48+1)*64+(9*64+1)*64+1028
    parts=[v[:-last]]
    for c in (m.tail[0],m.tail[2]):
        parts.extend([c.weight.detach().permute(2,3,1,0).numpy().reshape(-1),c.bias.detach().numpy()])
    parts.extend(t.detach().numpy().reshape(-1) for t in (m.fc.weight,m.fc.bias,m.eye.weight,m.eye.bias))
    result=np.concatenate(parts).astype('<f4')
    assert len(result)==116980+65
    return b'RIM28F32'+result.tobytes()
