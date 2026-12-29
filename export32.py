"""Quantized export. Balance validation accuracy and false alarms without test data."""
from train32 import Retina,torch,np,Path,D,data,json
from export31 import packed,calibrate,images
import struct,hashlib
@torch.no_grad()
def export():
    net=Retina().eval()
    net.load_state_dict(torch.load(D/'best.pt',weights_only=True))
    buf=packed(net)
    buf[:8]=b'RIM32Q08'
    w=net.eye.weight.flatten(1)
    scale=w.abs().amax(1).clamp_min(1e-10)/127
    q=(w/scale[:,None]).round().to(torch.int8)
    buf.extend(scale.numpy().astype('<f4').tobytes())
    buf.extend(net.eye.bias.numpy().astype('<f4').tobytes())
    buf.extend(q.numpy().tobytes())
    net.eye.weight.copy_((q*scale[:,None]).reshape_as(net.eye.weight))
    net.to(memory_format=torch.channels_last)
    v=images('val')
    _,y,t=data('val')
    z,h=[torch.cat(a).numpy() for a in zip(*(net(x) for x in v.split(48)))]
    y=y.numpy()
    cal=calibrate(z,y,t.numpy())
    # Optimize a regularized class-balanced objective on the validation set.
    ok=y>=0
    truth=y[ok]
    weights=(np.bincount(truth).mean()/np.bincount(truth))**.5
    best=(-1e9,)
    for i in np.arange(-.8,.41,.2):
        for j in np.arange(-.6,.81,.2):
            for k in np.arange(-.6,.81,.2):
                bias=np.array([0,i,j,k])
                p=(z[ok,:4]+bias).argmax(1)
                fp=int(((p==1)&(truth!=1)).sum())
                if fp>.08*(truth!=1).sum():continue
                score=weights[truth[p==truth]].sum()-.18*fp-2*(bias@bias)
                if score>best[0]:best=score,bias,fp,int((p==truth).sum())
    _,bias,fp,correct=best
    # Fold car and bicycle offsets into the packed FC bias, keep person adjustment separate.
    off=len(buf)-600-1024*7-7*4
    fc=np.frombuffer(buf,dtype='<f4',count=7,offset=off)
    fc[2:4]+=bias[2:4]
    del fc
    cal.update(bias=float(bias[1]),offsets=bias.tolist(),fp=fp,correct=correct)
    buf.extend(struct.pack('<4f',cal['bias'],*cal['thresholds']))
    assert len(buf)==373496<500000
    Path('32.bin').write_bytes(buf)
    cal.update(bytes=len(buf),sha256=hashlib.sha256(buf).hexdigest())
    Path('32.json').write_text(json.dumps(cal,indent=2)+'\n')
    z[:,:4]+=bias
    np.savez(D/'val.npz',z=z,h=h.transpose(0,2,3,1).reshape(len(v),147))
    print(cal)
if __name__=='__main__':export()
