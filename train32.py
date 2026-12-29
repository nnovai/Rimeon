"""Fit attention, last convolution and both classifiers on VOC 2007 + 2012."""
from train31 import data,torch,nn,F,json,Path,np
from net31 import Net
D=Path('build32')
torch.manual_seed(32)
class Retina(Net):
    def __init__(self):
        super().__init__()
        self.eye=nn.Conv2d(192,3,1)
        nn.init.zeros_(self.eye.weight)
        nn.init.constant_(self.eye.bias,-1.)
    def attend(self,a):
        heat=self.eye(a)
        prob=heat.amax(1,keepdim=True).sigmoid()
        gain=.72+.28*prob/(.05+prob.mean((2,3),keepdim=True))
        z=(self.conv5(a)*gain).mean((2,3))
        return self.fc(F.dropout(z,.17,self.training)),heat
    def forward(self,x):
        x=(x[:,[2,1,0]]/255.-self.mean)/self.std
        x=self.pool(self.conv1(x.contiguous(memory_format=torch.channels_last)))
        return self.attend(self.stage4(self.stage3(self.stage2(x))))
def maps(s):
    return torch.from_numpy(np.memmap(D/(s+'.f16'),dtype='<f2',mode='c').reshape(-1,192,7,7))
def local(s):
    z=torch.tensor(np.load('build/'+s+'.npz')['y12']).permute(0,3,1,2).float()
    return F.interpolate(z,size=7,mode='nearest-exact')
def main():
    net=Retina().to(memory_format=torch.channels_last)
    missing,extra=net.load_state_dict(torch.load('build31/best.pt',weights_only=True),strict=False)
    assert missing==['eye.weight','eye.bias'] and not extra
    net.requires_grad_(False)
    groups=[]
    for layer,lr in [(net.eye,.002),(net.conv5,.00034),(net.fc,.0007)]:
        layer.requires_grad_(True)
        groups.append(dict(params=layer.parameters(),lr=lr))
    voc=np.load(D/'voc.npz')
    _,y,t=data('train');_,vy,vt=data('val')
    x=torch.cat([maps('train'),maps('voc')]);vx=maps('val')
    y=torch.cat([y,torch.tensor(voc['y'])])
    t=torch.cat([t,torch.tensor(voc['t']).float()])
    l=torch.cat([local('train'),torch.tensor(voc['local']).permute(0,3,1,2).float()])
    assert len(x)==len(y)==len(t)==len(l)
    opt=torch.optim.AdamW(groups,weight_decay=.02)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,6)
    w=torch.tensor([1.,1.,2.1,3.4])
    log=[]
    for epoch in range(6):
        net.train()
        for i in torch.randperm(len(x)).split(96):
            a=x[i].float().contiguous(memory_format=torch.channels_last)
            z,h=net.attend(a)
            loss=F.cross_entropy(z[:,:4],y[i],ignore_index=-1,weight=w,label_smoothing=.025)
            mask=t[i]>=0
            loss+=.55*F.binary_cross_entropy_with_logits(z[:,4:][mask],t[i][mask])
            loc=F.binary_cross_entropy_with_logits(h,l[i].clamp_min(0),pos_weight=torch.tensor([4.,9.,15.])[:,None,None],reduction='none')
            loss+=.38*loc[l[i]>=0].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),4.)
            opt.step()
        schedule.step()
        net.eval()
        with torch.no_grad():
            z,h=[torch.cat(a) for a in zip(*(net.attend(v.float()) for v in vx.split(64)))]
            mask=vt>=0
            cost=F.cross_entropy(z[:,:4],vy,weight=w,ignore_index=-1)+.45*F.binary_cross_entropy_with_logits(z[:,4:][mask],vt[mask])
            row=dict(epoch=epoch+1,n_train=len(x),n_voc12=len(voc['y']),correct=int((z[:,:4].argmax(1)==vy).sum()),loss=float(cost))
            if not log or float(cost)<min(r['loss'] for r in log):
                torch.save(net.state_dict(),D/'best.pt')
            log.append(row)
            print(row,flush=True)
            Path('training32.json').write_text(json.dumps(log,indent=2)+'\n')
if __name__=='__main__':main()
