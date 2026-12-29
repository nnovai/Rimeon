"""Rimeon 0.31 transfer candidate. ShuffleNet V2 x0.5 topology, seven task logits."""
import torch
from torch import nn
import numpy as np
from pathlib import Path

def point(i,o,k=1,s=1):
    return [nn.Conv2d(i,o,k,s,k//2,bias=False),nn.BatchNorm2d(o),nn.ReLU()]
def depth(c,s):
    return [nn.Conv2d(c,c,3,s,1,groups=c,bias=False),nn.BatchNorm2d(c)]
class Block(nn.Module):
    def __init__(self,i,o,down):
        super().__init__()
        n=o//2
        self.branch1=nn.Sequential(*depth(i,2),*point(i,n)) if down else None
        self.branch2=nn.Sequential(*point(i if down else n,n),*depth(n,2 if down else 1),*point(n,n))
    def forward(self,x):
        if self.branch1 is None:a,b=x.chunk(2,1)
        else:a,b=self.branch1(x),x
        return torch.stack((a,self.branch2(b)),2).flatten(1,2).contiguous(memory_format=torch.channels_last)
def stage(i,o,n):
    return nn.Sequential(Block(i,o,True),*(Block(o,o,False) for _ in range(n-1)))
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1=nn.Sequential(*point(3,24,3,2))
        self.pool=nn.MaxPool2d(3,2,1)
        self.stage2=stage(24,48,4)
        self.stage3=stage(48,96,8)
        self.stage4=stage(96,192,4)
        self.conv5=nn.Sequential(*point(192,1024))
        self.fc=nn.Linear(1024,7)
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None],persistent=False)
        self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None],persistent=False)
    def features(self,x):
        x=(x[:,[2,1,0]]/255.-self.mean)/self.std
        x=self.pool(self.conv1(x.contiguous(memory_format=torch.channels_last)))
        return self.conv5(self.stage4(self.stage3(self.stage2(x)))).mean((2,3))
    def forward(self,x):
        return self.fc(self.features(x))

def images(split):
    x=np.memmap('build31/'+split+'.bgr',dtype='u1',mode='c').reshape(-1,224,224,3)
    return torch.from_numpy(x).permute(0,3,1,2)
