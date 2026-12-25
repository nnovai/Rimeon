from core import *
torch.manual_seed(23)
m=load('22')
x,y=getdata('train.json',0);v,l=getdata('train.json',1)
opt=torch.optim.AdamW(m.parameters(),lr=.00055)
sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,8)
best=1e6
for ep in range(8):
 m.train()
 for ix in torch.randperm(len(y)).split(48):
  u=x[ix];n=len(u);theta=torch.eye(2,3).repeat(n,1,1)
  theta[:,0,0]=torch.randint(2,(n,))*2-1
  theta[:,:,:2]*=.86+.18*torch.rand(n,1,1)
  theta[:,:,2]=torch.rand(n,2)*.15-.075
  u=F.grid_sample(u,F.affine_grid(theta,u.size(),align_corners=False),padding_mode='reflection',align_corners=False)
  u=u*(.87+.26*torch.rand(n,1,1,1))+torch.rand(n,1,1,1)*.3-.15
  loss=F.cross_entropy(m(u.contiguous(memory_format=torch.channels_last)),y[ix],label_smoothing=.025)
  opt.zero_grad();loss.backward();opt.step()
 sch.step();p=predict(m,v);err=-np.log(p[np.arange(len(l)),l.numpy()]+1e-9).mean()
 print(ep+1,float(err),float(np.mean(p.argmax(1)==l.numpy())),flush=True)
 if err<best:best=err;torch.save(m.state_dict(),'23.pt')
