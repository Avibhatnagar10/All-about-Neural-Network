import numpy as np


def update(p, g, state, t, rate, method):
    if method == "SGD":
        return p-rate*g, []
    m, v = state or (0., 0.)
    m = .9*m + .1*g
    v = .999*v + .001*g*g
    mh, vh = m/(1-.9**t), v/(1-.999**t)
    return p-rate*mh/(np.sqrt(vh)+1e-8), [m, v, mh, vh]

