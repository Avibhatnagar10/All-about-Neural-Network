import numpy as np
from sklearn.datasets import make_moons, make_circles, make_blobs
from sklearn.model_selection import train_test_split
from .gates import GATES, gate


def generate(c):
    n, noise, seed = c.samples, c.noise, c.seed
    rng = np.random.default_rng(seed)
    if c.dataset == "Two Moons":
        return make_moons(n, noise=noise, random_state=seed)
    if c.dataset == "Circles":
        return make_circles(n, factor=.4, noise=noise, random_state=seed)
    if c.multi:
        return make_blobs(n, centers=[[-1,-1],[1,-1],[0,1]], cluster_std=.32+noise,
                          random_state=seed)
    if c.reg:
        x = rng.uniform(-2,2,(n,c.inputs))
        return x, x @ (2/np.arange(1,c.inputs+1)) + .5 + rng.normal(0,noise,n)
    y = np.arange(n)%2
    r = rng.uniform(.05,1,n)
    angle = r*4 + y*np.pi
    return r[:,None]*np.column_stack((np.cos(angle),np.sin(angle)))+rng.normal(0,noise,(n,2)), y


class Data:
    def __init__(self,c):
        self.gate = c.dataset in GATES
        self.val = self.test = None
        if self.gate:
            self.raw, self.y = gate(c.dataset)
            self.mean, self.std = np.zeros(2), np.ones(2)
        else:
            x, y = generate(c)
            def split(x,y,size):
                return train_test_split(x,y,test_size=size,random_state=c.seed,
                                        stratify=None if c.reg else y)
            x, xt, y, yt = split(x,y,.15)
            x, xv, y, yv = split(x,y,c.validation/.85)
            if c.points:
                p = np.array(c.points)
                x, y = np.vstack([x,p[:,:2]]), np.append(y,p[:,2])
            self.mean, self.std = x.mean(0), x.std(0).clip(1e-10)
            self.raw, self.y = x, self.encode(c,y)
            self.val = (self.scale(xv), self.encode(c,yv))
            self.test = (self.scale(xt), self.encode(c,yt))
        self.x = self.scale(self.raw)
        self.grid = None
        if c.width == 2 and not c.reg:
            low, high = self.raw.min(0), self.raw.max(0)
            pad = (high-low)*.12
            self.bounds = [low-pad,high+pad]
            axes = np.linspace(*self.bounds, 48)
            self.grid = self.scale(np.array(np.meshgrid(axes[:,0],axes[::-1,1])).reshape(2,-1).T)

    def scale(self, x):
        return (x-self.mean)/self.std

    @staticmethod
    def encode(c,y):
        return np.eye(3)[y.astype(int)] if c.multi else y.reshape(-1,1)

