"""Train small independent class heads on frozen 6x6 and 12x12 activations.
Input NPZ arrays: f6 [N,6,6,C6], f12 [N,12,12,C12],
y6,y12 [N,H,W,3], y [N,3], ids [N] (unique string content hashes).
-1 denotes unknown. Use distinct train, validation and test hashes.
"""
import argparse, json, struct
from pathlib import Path
import numpy as np

def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-60,60)))
def load(path):
    with np.load(path,allow_pickle=False) as z:d={k:z[k] for k in z.files}
    n=len(d['ids'])
    if not n or d['ids'].dtype.kind not in 'US' or len(set(d['ids'].tolist()))!=n:raise ValueError('invalid/duplicate ids')
    if d['y'].shape!=(n,3) or not np.isin(d['y'],[-1,0,1]).all():raise ValueError('invalid labels')
    for s in (6,12):
        f=d[f'f{s}'];y=d[f'y{s}']
        if f.ndim!=4 or f.shape[:3]!=(n,s,s) or not 1<=f.shape[-1]<=256 or not np.isfinite(f).all():raise ValueError('invalid features')
        if y.shape!=(n,s,s,3) or not np.isin(y,[-1,0,1]).all():raise ValueError('invalid local labels')
    return d

def split_check(*d):
    seen=set()
    for x in d:
        ids=set(x['ids'].tolist())
        if seen&ids:raise ValueError('train/validation/test overlap')
        seen|=ids

def fit(f,y,epochs=20,seed=30):
    """Class-balanced BCE, ignore unknown targets. Normalize features then fold scaling into exported weights."""
    rng=np.random.default_rng(seed)
    x=f.reshape(-1,f.shape[-1]).astype(np.float32)
    y=y.reshape(-1,3).astype(np.float32)
    mu=x.mean(0);sd=np.maximum(x.std(0),1e-4);x=(x-mu)/sd
    w=rng.normal(0,.015,(x.shape[1],3)).astype(np.float32);b=np.zeros(3,np.float32)
    pos=(y==1).sum(0);neg=(y==0).sum(0)
    if np.any(pos==0) or np.any(neg==0):raise ValueError('every class needs positives and negatives')
    weight=np.sqrt(neg/pos).clip(1,16).astype(np.float32)
    m=np.zeros_like(w);v=m.copy();mb=np.zeros_like(b);vb=mb.copy();step=0
    for e in range(epochs):
        for idx in np.array_split(rng.permutation(len(x)),max(1,(len(x)+511)//512)):
            xx=x[idx];yy=y[idx];mask=yy>=0
            delta=(sigmoid(xx@w+b)-np.maximum(yy,0))*mask*np.where(yy==1,weight,1)
            delta/=max(1,mask.sum())
            gw=xx.T@delta+1e-4*w;gb=delta.sum(0);step+=1
            m=.9*m+.1*gw;v=.999*v+.001*gw*gw
            mb=.9*mb+.1*gb;vb=.999*vb+.001*gb*gb
            w-=.004*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
            b-=.004*(mb/(1-.9**step))/(np.sqrt(vb/(1-.999**step))+1e-8)
    w=w/sd[:,None];b=b-mu@w
    return w.astype('<f4'),b.astype('<f4')

def predict(d,heads,mode='dual'):
    scores=[]
    for s in ((6,) if mode=='coarse' else (6,12)):
        w,b=heads[s]
        if d[f'f{s}'].shape[-1]!=len(w):raise ValueError('feature channels mismatch')
        scores.append(sigmoid(d[f'f{s}']@w+b).max(axis=(1,2)))
    return np.maximum.reduce(scores)

def tune(scores,y):
    """Choose each threshold on validation only for balanced F1; no test access."""
    opt=[]
    for c in range(3):
        ok=y[:,c]>=0;p=scores[ok,c];t=y[ok,c]==1
        if not t.any() or t.all():raise ValueError('validation lacks positive/negative')
        u=np.unique(p); candidates=np.r_[0.,(u[:-1]+u[1:])*0.5,1.000001]
        best=(-1.,-1.,.5)
        for th in candidates:
            pred=p>=th;tp=(pred&t).sum();fp=(pred&~t).sum();fn=(~pred&t).sum()
            f1=2*tp/max(1,2*tp+fp+fn);prec=tp/max(1,tp+fp)
            best=max(best,(f1,prec,float(th)))
        opt.append(best[2])
    return np.array(opt,dtype='<f4')

def metrics(scores,y,threshold):
    pred=scores>=threshold;out=[]
    for c in range(3):
        valid=y[:,c]>=0;truth=y[:,c]==1
        tp=int((valid&truth&pred[:,c]).sum());fp=int((valid&~truth&pred[:,c]).sum())
        fn=int((valid&truth&~pred[:,c]).sum());tn=int((valid&~truth&~pred[:,c]).sum())
        out.append(dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn)))
    return out

def export(path,heads,thresholds):
    with open(path,'wb') as f:
        f.write(struct.pack('<4sIII',b'RM30',1,len(heads[6][0]),len(heads[12][0])))
        for s in (6,12):
            for a in heads[s]:f.write(a.astype('<f4').tobytes())
        for mode in ('coarse','dual'):f.write(thresholds[mode].astype('<f4').tobytes())

def main():
    p=argparse.ArgumentParser();p.add_argument('train');p.add_argument('val');p.add_argument('output')
    p.add_argument('--epochs',type=int,default=20);p.add_argument('--test');a=p.parse_args()
    if a.epochs<1:raise ValueError('epochs must be positive')
    tr,va=load(a.train),load(a.val);te=load(a.test) if a.test else None
    split_check(tr,va,*([te] if te is not None else []))
    heads={s:fit(tr[f'f{s}'],tr[f'y{s}'],a.epochs,30+s) for s in (6,12)}
    thresholds={m:tune(predict(va,heads,m),va['y']) for m in ('coarse','dual')}
    export(a.output,heads,thresholds)
    out={'train':len(tr['ids']),'validation':len(va['ids']),'head_bytes':Path(a.output).stat().st_size,'thresholds':{m:t.tolist() for m,t in thresholds.items()},'validation_metrics':{m:metrics(predict(va,heads,m),va['y'],t) for m,t in thresholds.items()}}
    if te is not None:out['test_metrics']={m:metrics(predict(te,heads,m),te['y'],t) for m,t in thresholds.items()}
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
