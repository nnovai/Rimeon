from core import *
import time,sys,resource
torch.set_num_threads(1)
v=sys.argv[1];m=load(v)
x,y=getdata('data.json',3)
with torch.inference_mode():
 def run(i):
  u=x[i:i+1]
  return ((m(u)+m(u.flip(3)))/2).argmax(1).item()
 for i in range(20):run(i)
 timings=[];pred=np.zeros(len(y),int)
 for order in [np.random.default_rng(i).permutation(len(y)) for i in range(5)]:
  times=[]
  for j in order:
   start=time.perf_counter_ns();pred[j]=run(int(j));times.append((time.perf_counter_ns()-start)/1e6)
  timings.append(times)
 rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
 cm=np.zeros((4,4),int);np.add.at(cm,(y.numpy(),pred),1)
 print(v,cm,np.trace(cm),np.percentile(timings,[50,95]),rss)
 json.dump(dict(pred=pred.tolist(),y=y.tolist(),cm=cm.tolist(),ms=timings,rss=rss),open(sys.argv[2]+'.json','w'))
