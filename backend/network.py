import numpy as np
from .initializers import weights
from .layers import forward
from .gradients import backward
from .optimizers import update
from .losses import losses


class Network:
    def __init__(self, sizes, names, loss="BCE", seed=42, init="Xavier", bias=True):
        self.names, self.loss, self.bias = names, loss, bias
        rng = np.random.default_rng(seed)
        self.params = [[weights(rng, n, m, init), np.zeros(m)]
                       for n, m in zip(sizes, sizes[1:])]
        self.clear()

    def clear(self):
        self.t = 0
        self.last = None
        self.state = [[[], []] for _ in self.params]

    def predict(self, x):
        return forward(x, self.params, self.names)

    def trace(self, x, y):
        a, z, d = self.predict(x)
        g, delta = backward(self.params, self.loss, y, a, z, d)
        return dict(a=[v[0] for v in a], z=[v[0] for v in z],
                    d=[v[0] for v in d], delta=[v[0] for v in delta],
                    g=g, loss=losses(self.loss, y, a[-1], z[-1])[0])

    def step(self, x, y, rate=.1, method="SGD"):
        with np.errstate(over="raise", invalid="raise"):
            grads, _ = backward(self.params, self.loss, y, *self.predict(x))
            new, states = [], []
            for pair, gradients, moments in zip(self.params, grads, self.state):
                row, state = [], []
                for k, (p, g, s) in enumerate(zip(pair, gradients, moments)):
                    q, stats = update(p, g, s[:2], self.t+1, rate, method)
                    if not np.all(np.abs(q) <= 1e8):
                        raise ValueError("Unstable update. Reduce the learning rate.")
                    row.append(q if self.bias or not k else p)
                    state.append(stats)
                new.append(row)
                states.append(state)
        self.t += 1
        self.last = dict(old=self.params, g=grads, moments=states, count=len(x),
                         rate=rate, method=method, t=self.t)
        self.params, self.state = new, states

