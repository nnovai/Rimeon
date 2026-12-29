"""End-to-end update of the eight original convolutions, plus joint presence prediction."""
from pathlib import Path
import torch,json,numpy as np
from torch import nn
from torch.nn import functional as F
from weights29 import decode
D=Path('build31')
D.mkdir(exist_ok=True)
torch.set_num_threads(6)
torch.manual_seed(31)
class Original(nn.Module):
    def __init__(self):
        super().__init__()
        v=torch.from_numpy(np.frombuffer(decode()[8:],'<f4').copy())
        blocks=[]
        ci=3
        for j,co in enumerate([16,16,32,32,48,48,64,64]):
            c=nn.Conv2d(ci,co,3,2-j%2,1)
            n=9*ci*co
            c.weight.data.copy_(v[:n].reshape(3,3,ci,co).permute(3,2,0,1))
            c.bias.data.copy_(v[n:n+co])
            blocks.extend([c,nn.ReLU()])
            v=v[n+co:];ci=co
        self.body=nn.Sequential(*blocks)
        self.fc=nn.Linear(256,4)
        self.fc.weight.data.copy_(v[:1024].reshape(4,256))
        self.fc.bias.data.copy_(v[1024:1028])
        self.multi=nn.Linear(256,3)
        self.multi.weight.data.copy_(self.fc.weight[1:]-self.fc.weight[:1])
        self.multi.bias.data.copy_(self.fc.bias[1:]-self.fc.bias[:1])
    def forward(self,x):
        z=self.body(x.float()/127.5-1)
        h=F.dropout(F.avg_pool2d(z,3).flatten(1),.15,self.training)
        return self.fc(h),self.multi(h)

def data(split):
    m={h:y for _,h,y,s,_ in json.loads(Path('manifest27.json').read_text()) if s==split}
    with np.load('build/'+split+'.npz') as d:
        ids=d['ids']; multi=torch.tensor(d['y']).float()
    x=np.fromfile('build/'+split+'.bgr','u1').reshape(-1,96,96,3)
    y=torch.tensor([m.get(h,-1) for h in ids])
    return torch.from_numpy(x).permute(0,3,1,2),y,multi

def train():
    m=Original().to(memory_format=torch.channels_last)
    x,y,t=data('train')
    vx,vy,vt=data('val')
    opt=torch.optim.AdamW([{'params':m.body[:8].parameters(),'lr':.00007},
                          {'params':m.body[8:].parameters(),'lr':.00018},
                          {'params':m.fc.parameters(),'lr':.00055},
                          {'params':m.multi.parameters(),'lr':.0015}],weight_decay=.025)
    epochs=8
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    log=[]
    for epoch in range(epochs):
        m.train()
        for i in torch.randperm(len(y)).split(64):
            u=x[i].float()
            flip=torch.rand(len(i))<.5
            u[flip]=u[flip].flip(3)
            u=(u*(.91+.18*torch.rand(len(i),1,1,1))+torch.randn(len(i),1,1,1)*6).clamp(0,255)
            p,q=m(u.contiguous(memory_format=torch.channels_last))
            loss=F.cross_entropy(p,y[i],weight=torch.tensor([1.,1.,1.55,2.1]),ignore_index=-1,label_smoothing=.025)
            bce=F.binary_cross_entropy_with_logits(q,t[i].clamp_min(0),reduction='none')
            loss+=.55*bce[t[i]>=0].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(),4.)
            opt.step()
        sched.step()
        m.eval()
        with torch.no_grad():
            p,q=[torch.cat(a) for a in zip(*(m(u) for u in vx.split(64)))]
            mask=vy>=0
            s=F.cross_entropy(p[mask],vy[mask])+.3*F.binary_cross_entropy_with_logits(q[vt>=0],vt[vt>=0])
            row=dict(epoch=epoch+1,val_loss=float(s),correct=int((p.argmax(1)==vy).sum()),n=int(mask.sum()))
            if not log or float(s)<min(r['val_loss'] for r in log):
                torch.save(m.state_dict(),D/'original.pt')
            log.append(row)
            print(row,flush=True)
            Path('training31.json').write_text(json.dumps(log,indent=2)+'\n')
if __name__=='__main__':train()
