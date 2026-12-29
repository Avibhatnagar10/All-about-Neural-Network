from time import perf_counter
import numpy as np
from .network import Network
from .schema import Config
from .datasets import Data
from .evaluation import evaluate


class Session:
    def __init__(self, c=None, params=None):
        c = self.c = c or Config()
        self.data = Data(c)
        names = [l.fn for l in c.layers]+["Linear" if c.reg else "Softmax" if c.multi else "Sigmoid"]
        sizes = [c.width]+[l.n for l in c.layers]+[3 if c.multi else 1]
        self.net = Network(sizes,names,c.loss,c.seed,c.init,c.bias)
        if params is not None:
            arrays = [[np.array(v,float) for v in pair] for pair in params]
            if len(arrays)!=len(names):
                raise ValueError("Wrong layer count")
            for row, expected in zip(arrays,self.net.params):
                for v, ref in zip(row, expected):
                    if v.shape!=ref.shape or not np.all(np.abs(v)<=1e8):
                        raise ValueError("Invalid parameter shape or value")
                if not c.bias and row[1].any():
                    raise ValueError("Bias disabled")
            self.net.params = arrays
        self.rng = np.random.default_rng(c.seed)
        self.index = 2 if self.data.gate else 0
        self.epoch = self.cursor = 0
        self.running = False
        self.duration = 0.
        self.custom = self.test = self.until = None
        self.order = np.arange(len(self.data.x))

    def train(self, one=False):
        start = perf_counter()
        if one:
            ids = [self.index]
        else:
            if self.cursor==0 and self.c.shuffle:
                self.rng.shuffle(self.order)
            ids = self.order[self.cursor:self.cursor+self.c.batch]
        self.net.step(self.data.x[ids],self.data.y[ids],self.c.rate,self.c.optimizer)
        self.test = None
        self.net.last["ids"] = ids.copy()
        if not one:
            self.cursor += len(ids)
            if self.cursor == len(self.order):
                self.cursor = 0
                self.epoch += 1
                if self.epoch >= (self.until or self.c.epochs):
                    self.running = False
        self.duration += perf_counter()-start

    def command(self,m):
        op = m.op
        if op == "import" and m.model:
            return Session(m.model.config,m.model.params)
        if op in ("reset","weights"):
            return Session(m.config or self.c)
        if op in ("pause","cancel"):
            self.running = False
        elif op == "select":
            if m.index>=len(self.order):
                raise ValueError("Invalid sample")
            self.index, self.custom = m.index, None
        elif op == "predict":
            if not m.x or len(m.x)!=self.c.width or max(map(abs,m.x))>1e5:
                raise ValueError("Check input dimensions or magnitude")
            if m.y is not None and (abs(m.y)>1e6 or
                    (not self.c.reg and m.y not in range(3 if self.c.multi else 2))):
                raise ValueError("Invalid target")
            self.custom = (np.array(m.x),m.y)
        elif self.running:
            raise ValueError("Pause first")
        elif op == "configure" and m.config:
            keep = {"epochs","rate","batch","optimizer","shuffle"}
            if self.c.model_dump(exclude=keep)!=m.config.model_dump(exclude=keep):
                raise ValueError("Reinitialize for architecture changes")
            if self.c.optimizer!=m.config.optimizer:
                self.net.clear()
            self.c = m.config
        elif op in ("start","epoch"):
            self.until = self.epoch+1 if op=="epoch" else self.c.epochs
            self.running = self.epoch < self.until
        elif op in ("batch","one"):
            if op=="one":
                self.custom = None
            self.train(op=="one")
        elif op == "test" and self.data.test:
            self.test = evaluate(self.net,self.c,*self.data.test)
        elif op == "edit":
            w,b = self.net.params[m.layer]
            if m.source is None:
                if not self.c.bias:
                    raise ValueError("Bias disabled")
                b[m.target] = m.value
            else:
                w[m.source,m.target] = m.value
            self.net.clear()
            self.test = None
        else:
            raise ValueError("Invalid command")
        return self

    def snapshot(self):
        d, net, c = self.data, self.net, self.c
        raw,y = d.raw[self.index], d.y[self.index]
        if self.custom:
            raw,target = self.custom
            y = None if target is None else d.encode(c,np.array([target]))[0]
        x = d.scale(raw[None,:])
        if y is None:
            a,z,s = net.predict(x)
            trace = dict(a=[v[0] for v in a],z=[v[0] for v in z],d=[v[0] for v in s])
        else:
            trace = net.trace(x,y[None,:])
        grid = None
        if d.grid is not None:
            pred = net.predict(d.grid)[0][-1]
            grid = pred.argmax(1) if c.multi else (pred.ravel()>=.5).astype(int)
        return dict(c=c.model_dump(), names=net.names, params=net.params, last=net.last,
                    running=self.running, epoch=self.epoch, cursor=self.cursor, duration=self.duration,
                    x=d.raw,y=d.y, mean=d.mean,std=d.std, gate=d.gate,
                    index=None if self.custom else self.index, raw=raw, target=y, trace=trace,
                    train=evaluate(net,c,d.x,d.y,True), val=evaluate(net,c,*d.val) if d.val else None,
                    test=self.test, grid=grid, bounds=getattr(d,"bounds",None))


