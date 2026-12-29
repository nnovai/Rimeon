"""Choose logit offsets and zoom budget with validation images only."""
import io,subprocess,json,hashlib
from pathlib import Path
import numpy as np
from prep29 import D,read,entries

def gap(v):
    s=np.sort(v,axis=1)
    return s[:,-1]-s[:,-2]

def calibrate():
    base=(D/'refined.bin').read_bytes()
    log=read('refine29.json')
    assert len(log)==8 and hashlib.sha256(base).hexdigest()==min(log,key=lambda t:t['loss'])['checkpoint']
    with (D/'val.pair').open('rb') as f:
        out=subprocess.check_output([str(D/'p29'),str(D/'refined.bin'),'--probe'],stdin=f)
    p=np.loadtxt(io.BytesIO(out)).reshape(-1,3,4)
    y=np.array([r[2] for r in entries()['val']])
    assert len(y)==len(p)==378
    a,b,c=p.transpose(1,0,2)
    def measure(z):
        pred=z.argmax(1)
        acc=float(np.mean(pred==y))
        rec=float(np.mean(pred[y==1]==1))
        fp=float(np.mean(pred[y!=1]==1))
        loss=float(np.mean(np.logaddexp.reduce(z,axis=1)-z[np.arange(len(y)),y]))
        return dict(accuracy=acc,recall=rec,false_positive_rate=fp,nll=loss)
    options=[]
    for bg in [0,.25,.5,.75,1.]:
        for person in [-.8,-.6,-.4,-.2,0,.2,.4]:
            bias=np.array([bg,person,0,0])
            for trigger in [.45,.75,1.,1.25,1.5]:
                one=gap(a+bias)<trigger
                for frac in [.2,.35,.5,.65]:
                    z=a+frac*(b-a)*one[:,None]
                    for retry in [.2,.45,.75]:
                        two=one&(gap(z+bias)<retry)
                        extra=(one.sum()+two.sum())/len(y)
                        if not .12<=extra<=.45 or not two.any():continue
                        final=z+.4*frac*(c-b)*two[:,None]+bias
                        r=measure(final)
                        # Keep sensitivity while penalizing false alarms beyond 70/588.
                        obj=(r['accuracy']-.35*max(0,.85-r['recall'])-.07*r['nll']
                            -.57*max(0,r['false_positive_rate']-70/588)-.02*extra)
                        params=[float(x) for x in [*bias,trigger,frac,retry,.4]]
                        options.append((obj,params,{**r,'mean_extra':float(extra)}))
    obj,params,r=max(options)
    binary=base+np.asarray(params,'<f4').tobytes()
    assert len(binary)==468740 and len(binary)<500000
    Path('29.bin').write_bytes(binary)
    np.savetxt('weights29.txt',np.frombuffer(binary[8:],'<f4').reshape(-1,3),fmt='%.9g')
    result={'params':params,'uncalibrated':measure(a),'map':measure(a+params[:4]),
            'on':r,'candidates':len(options),'sha256':hashlib.sha256(binary).hexdigest()}
    Path('calibration29.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)

if __name__=='__main__':calibrate()
