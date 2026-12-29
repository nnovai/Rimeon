"""Fold batch normalization and quantize filters independently. Select on validation only."""
from train31 import data,D,torch,nn,F,json,Path,np
from net31 import Net,images
import hashlib,struct,sys
from torch.nn.utils import fuse_conv_bn_eval
def packed(m):
    blob=bytearray(b'RIM31Q08')
    def emit(layer):
        w=layer.weight.detach().flatten(1)
        scale=w.abs().amax(1).clamp_min(1e-10)/127
        q=(w/scale[:,None]).round().to(torch.int8)
        blob.extend(scale.numpy().astype('<f4').tobytes())
        blob.extend(layer.bias.detach().numpy().astype('<f4').tobytes())
        blob.extend(q.numpy().tobytes())
        layer.weight.data.copy_((q*scale[:,None]).reshape_as(layer.weight))
    for seq in list(m.modules()):
        if isinstance(seq,nn.Sequential):
            for i,c in enumerate(seq):
                if isinstance(c,nn.Conv2d):
                    seq[i]=fuse_conv_bn_eval(c,seq[i+1])
                    seq[i+1]=nn.Identity()
                    emit(seq[i])
    emit(m.fc)
    return blob
def calibrate(z,y,t):
    mask=y>=0
    # Only penalize the person logit. Prefer smaller adjustments on ties.
    opts=[]
    for delta in np.arange(0,2.01,.05):
        a=z[mask,:4].copy()
        a[:,1]-=delta
        p=a.argmax(1);truth=y[mask]
        fp=int(((p==1)&(truth!=1)).sum())
        correct=int((p==truth).sum())
        opts.append((fp<=.08*(truth!=1).sum(),correct-.2*fp,-delta,correct,fp))
    _,_,d,correct,fp=max(opts)
    thresholds=[]
    for c in range(3):
        valid=t[:,c]>=0
        truth=t[valid,c]==1
        s=z[valid,4+c]
        best=(-1.,0.)
        u=np.unique(s)
        for th in np.r_[u[0]-.01,(u[1:]+u[:-1])*.5,u[-1]+.01]:
            p=s>=th
            if c==0 and (p&~truth).sum()>.10*(~truth).sum():continue
            best=max(best,(float(2*(p&truth).sum()/(p.sum()+truth.sum())),float(th)))
        thresholds.append(best[1])
    return dict(bias=float(d),thresholds=thresholds,correct=correct,fp=fp)
@torch.no_grad()
def main():
    model=Net().eval()
    model.load_state_dict(torch.load(D/sys.argv[1],map_location='cpu',weights_only=True))
    blob=packed(model)
    model.to(memory_format=torch.channels_last)
    vx=images('val');_,y,t=data('val')
    z=torch.cat([model(i) for i in vx.split(48)]).numpy()
    pars=calibrate(z,y.numpy(),t.numpy())
    blob.extend(struct.pack('<4f',pars['bias'],*pars['thresholds']))
    assert len(blob)<500000
    output=Path(sys.argv[2])
    output.write_bytes(blob)
    pars.update(bytes=len(blob),sha256=hashlib.sha256(blob).hexdigest(),source=sys.argv[1])
    output.with_suffix('.json').write_text(json.dumps(pars,indent=2)+'\n')
    np.savetxt(D/'val31.txt',z)
    print(pars)
if __name__=='__main__':main()
