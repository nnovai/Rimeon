import cv2,numpy as np,json,hashlib,joblib
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(4)
torch.manual_seed(22)
def net():
 layers=[];c=3
 for n in (16,32,48,64):
  layers.extend([nn.Conv2d(c,n,3,2,1,bias=False),nn.BatchNorm2d(n),nn.ReLU(),nn.Conv2d(n,n,3,1,1,bias=False),nn.BatchNorm2d(n),nn.ReLU()])
  c=n
 return nn.Sequential(*layers,nn.AdaptiveAvgPool2d(2),nn.Flatten(),nn.Dropout(.25),nn.Linear(256,4))
def tensor(a):return torch.tensor(np.stack(a)).permute(0,3,1,2).float()/127.5-1
def predict(m,x):
 m.eval()
 with torch.no_grad():return ((m(x)+m(x.flip(3)))/2).softmax(1).numpy()
def getdata(file,k):
 a=[];b=[]
 for p,h,y,t in json.load(open(file)):
  if t!=k:continue
  path=Path('..')/p
  assert hashlib.sha256(path.read_bytes()).hexdigest()==h
  a.append(cv2.resize(cv2.imread(str(path)),(96,96),interpolation=cv2.INTER_AREA));b.append(y)
 return tensor(a),torch.tensor(b)
def load(v):
 m=net();m.load_state_dict(torch.load(v+'.pt',map_location='cpu',weights_only=True));return m.eval().to(memory_format=torch.channels_last)
