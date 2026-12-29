"""Merge sources and reserve the original validation/test sets before training."""
from collections import Counter,defaultdict
import random, json, sys
from prep28 import D,read

class Index:
    def __init__(self):
        self.h=set()
        self.index=[defaultdict(list) for _ in range(5)]
        self.flickr=set()
    def insert(self,r,keep=False):
        key,h,y,split,fid,signatures,*_=r
        # 5 disjoint bit slices guarantee at least one match within distance 4.
        if not keep:
            if h in self.h or (fid and fid in self.flickr):return False
            for s in set(signatures[::2]):
                for j,tab in enumerate(self.index):
                    for t in tab.get((s>>(13*j))&8191,()):
                        if (t^s).bit_count()<=4:return False
        self.h.add(h)
        if fid:self.flickr.add(fid)
        for s in set(signatures):
            for j,tab in enumerate(self.index):
                tab[(s>>(13*j))&8191].append(s)
        return True

def merge(stages):
    idx=Index()
    selected=[]
    pools=[[] for _ in range(4)]
    for src in stages:
        rows=read(D/(src+'.json'))
        for i,r in enumerate(rows):
            if not idx.insert(r,src=='old'):continue
            key,h,y,sp,fid,sig,boxes,rect=r
            if sp not in ('train','val'):continue
            item=[key,h,y,sp,src,i,boxes,rect]
            if src=='old':selected.append(item)
            else:pools[y].append(item)
        print(src,list(map(len,pools)),flush=True)
    assert Counter(r[3] for r in selected)=={'train':3937,'val':410}
    rng=random.Random(28)
    for p in pools:rng.shuffle(p)
    need=20000-3937
    amount=need-len(pools[2])-len(pools[3])
    n=min(len(pools[1]),max(amount//2,amount-len(pools[0])))
    selected+=pools[2]+pools[3]+pools[1][:n]+pools[0][:amount-n]
    assert len(selected)==20410
    assert len(set(r[1] for r in selected))==len(selected)
    print('class',Counter(r[2] for r in selected if r[3]=='train'))
    print('source',Counter(r[4] for r in selected if r[3]=='train'))
    (D/'enrolled.json').write_text(json.dumps(selected))

if __name__=='__main__':
    merge(['old','voc12',*sys.argv[1:]])
