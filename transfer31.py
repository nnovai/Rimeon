from train31 import data,D,torch,nn,F,json,Path
from net31 import Net,images
import hashlib,time
torch.manual_seed(310)
path=D/'shuffle.pth'
if hashlib.sha256(path.read_bytes()).hexdigest()!='f707e7126e8601ea5fa0e272e0f35c52807773d603bcb11e611fa04a0b0880fd':
    raise ValueError('unexpected reference checkpoint')
state=torch.load(path,map_location='cpu',weights_only=False)
m=Net().to(memory_format=torch.channels_last)
missing,unexpected=m.load_state_dict({k:v for k,v in state.items() if not k.startswith('fc.')},strict=False)
assert missing==['fc.weight','fc.bias'] and not unexpected
x,v=images('train'),images('val')
_,y,t=data('train')
_,vy,vt=data('val')
def loss(z,y,t):
    a=F.cross_entropy(z[:,:4],y,weight=torch.tensor([1.,1.,1.7,2.6]),label_smoothing=.02,ignore_index=-1)
    b=F.binary_cross_entropy_with_logits(z[:,4:][t>=0],t[t>=0])
    return a+.65*b
@torch.no_grad()
def cache(x):
    return torch.cat([m.features(i) for i in x.split(64)])
log=[]
@torch.no_grad()
def check(name,z):
    mask=vy>=0
    s=float(loss(z,vy,vt))
    row=dict(phase=name,loss=s,correct=int((z[:,:4].argmax(1)==vy).sum()),n=int(mask.sum()))
    if not log or s<min(r['loss'] for r in log):
        torch.save(m.state_dict(),D/'best.pt')
    log.append(row)
    print(row,flush=True)
    Path('transfer31.json').write_text(json.dumps(log,indent=2)+'\n')
m.eval()
a,b=cache(x),cache(v)
print('cached',a.shape,flush=True)
opt=torch.optim.AdamW(m.fc.parameters(),lr=.003)
for ep in range(10):
    for i in torch.randperm(len(x)).split(128):
        opt.zero_grad()
        loss(m.fc(F.dropout(a[i],.25)),y[i],t[i]).backward()
        opt.step()
    check('head'+str(ep+1),m.fc(b))
m.load_state_dict(torch.load(D/'best.pt',weights_only=True))
opt=torch.optim.AdamW([{'params':[p for n,p in m.named_parameters() if not n.startswith('fc.')],'lr':.00016},
                       {'params':m.fc.parameters(),'lr':.00055}],weight_decay=.01)
sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,3)
for ep in range(3):
    m.train()
    for i in torch.randperm(len(x)).split(48):
        u=x[i].float()
        flip=torch.rand(len(i))<.5
        u[flip]=u[flip].flip(3)
        u=(u*(.91+.18*torch.rand(len(i),1,1,1))).clamp(0,255)
        opt.zero_grad(set_to_none=True)
        z=m.fc(F.dropout(m.features(u),.2))
        loss(z,y[i],t[i]).backward()
        nn.utils.clip_grad_norm_(m.parameters(),4.)
        opt.step()
    sched.step()
    m.eval()
    check('full'+str(ep+1),m.fc(cache(v)))
    torch.save(m.state_dict(),D/('full%d.pt'%(ep+1)))
