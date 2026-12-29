import numpy as np


def activate(name, z):
    if name == "Sigmoid":
        return np.exp(-np.logaddexp(0, -z))
    if name == "Softmax":
        e = np.exp(z - z.max(axis=-1, keepdims=True))
        return e / e.sum(axis=-1, keepdims=True)
    if name == "Tanh":
        return np.tanh(z)
    if name == "ReLU":
        return np.maximum(z, 0)
    if name == "Leaky ReLU":
        return np.where(z > 0, z, .01*z)
    if name == "Linear":
        return z
    raise ValueError(name)


def derivative(name, z, a):
    # Softmax diagonal only for the inspector. Training uses its full
    # Jacobian combined with cross entropy, which simplifies to p - y.
    if name in ("Sigmoid", "Softmax"):
        return a*(1-a)
    if name == "Tanh":
        return 1-a*a
    if name in ("ReLU", "Leaky ReLU"):
        return np.where(z > 0, 1., 0. if name == "ReLU" else .01)
    return np.ones_like(z)

