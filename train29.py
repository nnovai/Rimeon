"""Fine-tune Rimeon's last two blocks and three spatial evidence maps."""
import torch, json, hashlib
import numpy as np
from torch import nn
from torch.nn import functional as F
from pathlib import Path
from model28 import initialize
from train28 import load
from prep29 import D, read
import weights28

torch.set_num_threads(1)
TAIL=(9*48+1)*64+(9*64+1)*64+1028
PREFIX=116980-TAIL

class V2(nn.Module):
    def __init__(self):
        super().__init__()
        _,m=initialize()
        self.tail,self.fc=m.tail,m.fc
        self.maps=nn.Conv2d(64,3,1)
        self.restore(weights28.decode())

    @torch.no_grad()
    def restore(self,blob):
        v=torch.from_numpy(np.frombuffer(blob[8:],'<f4').copy())[PREFIX:]
        for c in [self.tail[0],self.tail[2]]:
            n=c.weight.numel()
            c.weight.copy_(v[:n].reshape(3,3,-1,64).permute(3,2,0,1))
            c.bias.copy_(v[n:n+64])
            v=v[n+64:]
        self.fc.weight.copy_(v[:1024].reshape(4,256))
        self.fc.bias.copy_(v[1024:1028])
        v=v[1028:]
        if len(v)==65:
            self.maps.weight.copy_(v[:64].reshape(1,64,1,1).repeat(3,1,1,1))
            self.maps.bias.fill_(v[-1]-.7)
        else:
            self.maps.weight.copy_(v[:192].reshape(3,64,1,1))
            self.maps.bias.copy_(v[192:195])

    def forward(self,x):
        h=self.tail[1](self.tail[0](x))
        z=self.tail[3](self.tail[2](h))
        m=self.maps(h)
        mass=(1+.5*m.amax(1,keepdim=True)).clamp(.03,3).square()
        gate=.6+.4*mass/mass.mean((2,3),keepdim=True)
        def head(a):
            return self.fc(F.dropout(F.avg_pool2d(a,3).flatten(1),.2,self.training))
        return head(z),head(z*gate),m.flatten(2)

    @torch.no_grad()
    def blob(self):
        v=np.frombuffer(weights28.decode()[8:],'<f4')
        parts=[v[:PREFIX]]
        for c in (self.tail[0],self.tail[2]):
            parts.extend([c.weight.detach().permute(2,3,1,0).numpy().reshape(-1),c.bias.detach().numpy()])
        parts.extend(p.detach().numpy().reshape(-1) for p in (self.fc.weight,self.fc.bias,self.maps.weight,self.maps.bias))
        return b'RIM29F32'+np.concatenate(parts).astype('<f4').tobytes()

def train():
    torch.manual_seed(29)
    rows=read('manifest28.json')
    x,y,t,valid,g=load(rows)
    print('sources',len(g['train']),'extra',len(g['extra']),flush=True)
    m=V2().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW([{'params':m.tail.parameters(),'lr':.00038},
                           {'params':m.fc.parameters(),'lr':.00085},
                           {'params':m.maps.parameters(),'lr':.005}],weight_decay=.025)
    epochs=9
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    c=torch.bincount(y[g['train']]).float()
    weight=(c.mean()/c)**.73
    wt=torch.tensor([4.5,9.,13.]).reshape(1,3,1)
    best=1e9
    log=[]
    for ep in range(1,epochs+1):
        m.train()
        extra=g['extra'][torch.randperm(len(g['extra']))[:5400]]
        ix=torch.cat((g['train'],extra))
        for i in ix[torch.randperm(len(ix))].split(128):
            u=x[i].float().contiguous(memory_format=torch.channels_last)
            u=F.dropout2d(u,.035,training=True)*(.91+.18*torch.rand(len(i),1,1,1))
            a,b,z=m(u)
            ce=lambda p:F.cross_entropy(p,y[i],weight=weight,label_smoothing=.02)
            guide=t[i,None,:]*F.one_hot(y[i],4)[:,1:,None]
            local=F.binary_cross_entropy_with_logits(z,guide,pos_weight=wt,reduction='none').mean((1,2))
            loss=.45*ce(a)+.55*ce(b)+.55*(local*valid[i]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(),4.)
            opt.step()
        sched.step()
        m.eval()
        record={'epoch':ep}
        with torch.no_grad():
            for name in ('whole','crop','legacy'):
                ids=g[name]
                p=torch.cat([m(x[i].float())[1] for i in ids.split(96)])
                record[name]=[float(F.cross_entropy(p,y[ids])),int((p.argmax(1)==y[ids]).sum())]
        score=sum(record[k][0]*w for k,w in [('whole',.65),('crop',.25),('legacy',.1)])
        record['loss']=score
        if score<best:
            best=score
            blob=m.blob()
            (D/'base.bin').write_bytes(blob)
            record['checkpoint']=hashlib.sha256(blob).hexdigest()
        log.append(record)
        print(record,flush=True)
        Path('train29.json').write_text(json.dumps(log,indent=2)+'\n')

if __name__=='__main__':train()
