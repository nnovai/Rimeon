"""Second training stage. Unfreeze blocks 5-6, retain an untouched validation set."""
from train29 import *
from train28 import target

def prepare(stem,rows):
    features=D/'block4.f16'
    maps={src:np.memmap(Path('../data28')/(src+'.raw'),'u1','r').reshape(-1,2,96,96,3) for src in {r[4] for r in rows}}
    jobs=[];y=[];t=[];valid=[]
    g={name:[] for name in ['train','extra','whole','crop','legacy']}
    for key,_,label,split,src,j,boxes,rect in rows:
        def add(view,kind,guide):
            g[kind].append(len(jobs))
            jobs.append((src,j,view,view and kind=='extra'))
            y.append(label)
            t.append(target(boxes) if guide else np.zeros(36))
            valid.append(guide)
        if split=='train':
            add(0,'train',bool(boxes) or label==0)
            if rect and label:add(1,'extra',False)
        elif key.startswith('07/'):
            add(0,'whole',False)
            add(1,'crop',False)
        else:add(0,'legacy',False)
    x=np.memmap(features,'<f2','w+',shape=(len(jobs),24,24,32))
    with torch.no_grad():
        for i in range(0,len(jobs),96):
            a=np.stack([maps[s][j,v,:,::-1 if mirror else 1,:] for s,j,v,mirror in jobs[i:i+96]])
            z=stem(torch.from_numpy(a).permute(0,3,1,2).float()/127.5-1)
            x[i:i+len(a)]=z.permute(0,2,3,1).numpy()
            if i%4800==0:print('prepared',i,len(jobs),flush=True)
    return torch.from_numpy(x).permute(0,3,1,2),torch.tensor(y),torch.tensor(np.stack(t),dtype=torch.float),torch.tensor(valid),{k:torch.tensor(v) for k,v in g.items()}

def refine():
    torch.manual_seed(2902)
    stem,_=initialize()
    m=V2().to(memory_format=torch.channels_last)
    blob=(D/'base.bin').read_bytes()
    assert hashlib.sha256(blob).hexdigest()==min(read('train29.json'),key=lambda e:e['loss'])['checkpoint']
    m.restore(blob)
    block=stem[8:].requires_grad_(True)
    x,y,t,valid,g=prepare(stem[:8],read('manifest28.json'))
    opt=torch.optim.AdamW([{'params':block.parameters(),'lr':.00034},
                       {'params':m.tail.parameters(),'lr':.00032},
                       {'params':m.fc.parameters(),'lr':.00065},
                       {'params':m.maps.parameters(),'lr':.0018}],weight_decay=.02)
    epochs=7
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    counts=torch.bincount(y[g['train']]).float()
    weight=(counts.mean()/counts)**.7
    wt=torch.tensor([4.5,9.,13.]).reshape(1,3,1)
    log=[]
    best=1e6
    for ep in range(epochs+1):
        if ep:
            block.train();m.train()
            ix=torch.cat([g['train'],g['extra'][torch.randperm(len(g['extra']))[:5400]]])
            for i in ix[torch.randperm(len(ix))].split(96):
                u=x[i].float().contiguous(memory_format=torch.channels_last)
                u=F.dropout2d(u,.025,training=True)*(.9+.2*torch.rand(len(i),1,1,1))
                a,b,z=m(block(u))
                guide=t[i,None,:]*F.one_hot(y[i],4)[:,1:,None]
                local=F.binary_cross_entropy_with_logits(z,guide,pos_weight=wt,reduction='none').mean((1,2))
                ce=lambda p:F.cross_entropy(p,y[i],weight=weight,label_smoothing=.02)
                loss=.35*ce(a)+.65*ce(b)+.5*(local*valid[i]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(list(block.parameters())+list(m.parameters()),4.)
                opt.step()
            schedule.step()
        block.eval();m.eval()
        record={'epoch':ep}
        with torch.no_grad():
            for name in ('whole','crop','legacy'):
                ids=g[name]
                p=torch.cat([m(block(x[i].float()))[1] for i in ids.split(96)])
                record[name]=[float(F.cross_entropy(p,y[ids])),int((p.argmax(1)==y[ids]).sum())]
        score=sum(record[k][0]*w for k,w in [('whole',.65),('crop',.25),('legacy',.1)])
        record['loss']=score
        if score<best:
            best=score
            mid=b''.join(c.weight.detach().permute(2,3,1,0).numpy().astype('<f4').tobytes()+c.bias.detach().numpy().astype('<f4').tobytes() for c in (block[0],block[2]))
            data=m.blob()
            pos=8+4*PREFIX
            data=data[:pos-len(mid)]+mid+data[pos:]
            if ep==0:assert data==blob
            (D/'refined.bin').write_bytes(data)
            record['checkpoint']=hashlib.sha256(data).hexdigest()
        log.append(record)
        Path('refine29.json').write_text(json.dumps(log,indent=2)+'\n')
        print(record,flush=True)
if __name__=='__main__':refine()
