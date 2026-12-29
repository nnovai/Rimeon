"""Materialize frozen CNN feature maps. No gradients or batch statistics."""
import sys,time
from model28 import torch, np, initialize
from prep28 import read,D

def cache(src,stem):
    if not (D/(src+'.json')).exists():raise FileNotFoundError(src)
    rows=read(D/(src+'.json'))
    x=np.memmap(D/(src+'.raw'),'u1','r',shape=(len(rows)*2,96,96,3))
    out=np.memmap(D/(src+'.f16'),'<f2','w+',shape=(len(rows)*2,12,12,48))
    ix=[]
    for j,r in enumerate(rows):
        if r[3] not in ('train','val'):continue
        ix.append(2*j)
        if r[7] and (r[2]!=0 or r[3]=='val'):ix.append(2*j+1)
    with torch.no_grad():
        for i in range(0,len(ix),96):
            k=ix[i:i+96]
            raw=x[k]
            # Flip training crop views only. Targets for these are class-only.
            flip=np.array([v%2==1 and rows[v//2][3]=='train' for v in k])
            raw[flip]=raw[flip,:,::-1,:]
            z=stem(torch.from_numpy(raw).permute(0,3,1,2).float()/127.5-1)
            out[k]=z.permute(0,2,3,1).numpy()
            if i%4800==0:print(src,i,len(ix),flush=True)
    out.flush()
    print('ready',src,flush=True)
    (D/(src+'.ready')).touch()

if __name__=='__main__':
    stem,_=initialize()
    for s in sys.argv[1:]:cache(s,stem)
