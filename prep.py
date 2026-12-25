import numpy as np,json,cv2,hashlib,sys
from pathlib import Path
def sig(p):
 a=cv2.resize(cv2.imread('../'+p,0),(24,24),interpolation=cv2.INTER_AREA).astype('f')
 return a,a-a.mean()
def dataset():
 return [[('photos/' if j<274 else 'new/')+f,h,y,k] for j,(f,h,y,k) in enumerate(json.load(open('all.json')))]
if __name__=='__main__':
 split=sys.argv[1]
 rows=dataset() if split=='extra' else json.load(open('train.json'))
 seen=np.empty((len(rows)+1000,2,24,24),'f')
 for j,r in enumerate(rows):seen[j]=sig(r[0])
 names=sorted(Path('../'+split).glob('*.jpg'))
 excluded=open(split+'.txt').read().split()
 for i,f in enumerate(names):
  p=str(f)[3:];y=int(f.name[0])
  if str(i) in excluded:continue
  a=np.array(sig(p));ref=seen[:len(rows)]
  if any((abs(ref-b).mean((2,3))<[15,11]).any() for b in (a,a[:,:,::-1])):continue
  seen[len(rows)]=a
  rows.append([p,hashlib.sha256(f.read_bytes()).hexdigest(),y,0 if split=='extra' else 3])
 json.dump(rows,open('train.json' if split=='extra' else 'data.json','w'))
 for k in range(4):print(k,np.bincount([y for p,h,y,t in rows if t==k]))
