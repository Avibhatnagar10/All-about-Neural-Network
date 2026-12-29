import numpy as np


def losses(kind, y, a, z):
    # Work in logits to avoid log(0) even for saturated predictions.
    if kind == "BCE":
        return np.logaddexp(0, np.where(y == 1, -z, z)).ravel()
    if kind == "CCE":
        shifted = z-z.max(axis=1, keepdims=True)
        return np.logaddexp.reduce(shifted, axis=1)-(y*shifted).sum(axis=1)
    return ((a-y)**2).mean(axis=1)


def output_delta(kind, y, a, slope):
    if kind == "MSE":
        return 2*(a-y)*slope/a.shape[1]
    return a-y

