"""Compare learned spatial logits and class scores across PyTorch and C++."""
from model28 import torch,initialize,np
from weights28 import decode
from bench28 import D,run,compile_engine

def check():
    compile_engine()
    x=np.fromfile(D/'whole.bgr','u1').reshape(-1,96,96,3)[:128]
    a,_=run('28',x.tobytes())
    stem,m=initialize()
    v=torch.from_numpy(np.frombuffer(decode()[8:],'<f4').copy())
    v=v[-(65+1028+(9*48+1)*64+(9*64+1)*64):]
    with torch.no_grad():
        for c in [m.tail[0],m.tail[2]]:
            n=c.weight.numel()
            c.weight.copy_(v[:n].reshape(3,3,-1,64).permute(3,2,0,1))
            c.bias.copy_(v[n:n+64])
            v=v[n+64:]
        m.fc.weight.copy_(v[:1024].reshape(4,256))
        m.fc.bias.copy_(v[1024:1028])
        m.eye.weight.copy_(v[1028:1092].reshape(1,64,1,1))
        m.eye.bias.copy_(v[-1:])
        z,focus=m.eval()(stem(torch.from_numpy(x).permute(0,3,1,2).float()/127.5-1))
        assert np.array_equal(focus.argmax(1).numpy(),a[:,1])
        assert np.array_equal(z.argmax(1).numpy(),a[:,0])
        error=np.abs(z.softmax(1).numpy()-a[:,3:]).max()
        print(len(a),'images, score max abs error',error)
        assert error<1e-4

if __name__=='__main__':check()
