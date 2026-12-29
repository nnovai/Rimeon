"""Train attention and last two Rimeon convolutions using 20,000 unique sources."""
from model28 import initialize, pack, torch, F, np
from prep28 import D,read
from pathlib import Path
import json,time,hashlib

def target(boxes):
    # A soft target on the fixed six-by-six grid, with a minimum radius for
    # targets smaller than one cell. Peak locations at evaluation are unguided.
    t=np.zeros((6,6),np.float32)
    c=(np.arange(6)+.5)/6
    for _,x,y,r,b in boxes:
        dx=(c-.5*(x+r))/max(.075,(r-x)*.46)
        dy=(c-.5*(y+b))/max(.075,(b-y)*.46)
        t=np.maximum(t,np.exp(-.5*(dx**2+dy[:,None]**2)))
    return t.flatten()

def load(rows):
    maps={}
    for src in sorted(set(r[4] for r in rows)):
        maps[src]=np.memmap(D/(src+'.f16'),'<f2','r').reshape(-1,12,12,48)
    # One full frame per training source. Optional second views share its ID.
    X=[];Y=[];T=[];valid=[]
    groups={k:[] for k in ('train','extra','legacy','whole','crop')}
    def append(view,group,focus):
        groups[group].append(len(X))
        X.append(maps[src][2*j+view])
        Y.append(y)
        T.append(target(boxes) if focus else np.zeros(36))
        valid.append(focus)
    for key,h,y,split,src,j,boxes,rect in rows:
        if split=='train':
            append(0,'train',bool(boxes) or y==0)
            if y and rect:append(1,'extra',False)
        elif split=='val' and key.startswith('07/'):
            append(0,'whole',False)
            append(1,'crop',False)
        elif split=='val':
            append(0,'legacy',False)
        else:raise ValueError(split)
    assert len(groups['train'])==20000 and len(groups['whole'])==378
    x=torch.from_numpy(np.stack(X)).permute(0,3,1,2)
    assert torch.isfinite(x).all()
    return x,torch.tensor(Y),torch.tensor(np.stack(T),dtype=torch.float),torch.tensor(valid),{k:torch.tensor(v) for k,v in groups.items()}

def train():
    torch.manual_seed(28)
    rows=read(D/'enrolled.json')
    assert len({r[1] for r in rows})==len(rows)
    x,y,t,valid,g=load(rows)
    print({k:len(v) for k,v in g.items()},torch.bincount(y[g['train']]),flush=True)
    _,m=initialize()
    opt=torch.optim.AdamW([{'params':m.tail.parameters(),'lr':.00048},
                           {'params':m.fc.parameters(),'lr':.0012},
                           {'params':m.eye.parameters(),'lr':.004}],weight_decay=.01)
    epochs=7
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    counts=torch.bincount(y[g['train']]).float()
    weights=(counts.mean()/counts)**.65
    best=1e9
    log=[]
    for ep in range(epochs+1):
        start=time.monotonic()
        if ep:
            m.train()
            extra=g['extra'][torch.randperm(len(g['extra']))[:len(g['extra'])//2]]
            indices=torch.cat((g['train'],extra))
            for i,ix in enumerate(indices[torch.randperm(len(indices))].split(128)):
                u=x[ix].float().contiguous(memory_format=torch.channels_last)
                u=u*(.9+.2*torch.rand(len(ix),1,1,1))
                pred,point=m(u)
                cls=F.cross_entropy(pred,y[ix],weight=weights,label_smoothing=.025)
                loc=F.binary_cross_entropy_with_logits(point,t[ix],pos_weight=torch.tensor(4.),reduction='none').mean(1)
                loss=cls+.38*(loc*valid[ix]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),5.)
                opt.step()
                if i%100==0:print(ep,i,round(loss.item(),4),flush=True)
            sched.step()
        m.eval()
        with torch.no_grad():
            record={'epoch':ep}
            for name in ('whole','crop','legacy'):
                ids=g[name]
                p=torch.cat([m(x[ix].float())[0] for ix in ids.split(96)])
                record[name]=[float(F.cross_entropy(p,y[ids])),int((p.argmax(1)==y[ids]).sum())]
        score=sum(record[k][0]*w for k,w in [('whole',.55),('crop',.30),('legacy',.15)])
        record['score']=score
        record['seconds']=time.monotonic()-start
        if ep and score<best:
            best=score
            blob=pack(m)
            Path('28.bin').write_bytes(blob)
            record['saved_sha256']=hashlib.sha256(blob).hexdigest()
        print(record,flush=True)
        log.append(record)
        Path('train28.json').write_text(json.dumps(log,indent=2)+'\n')
    assert best<1e9

if __name__=='__main__':train()
