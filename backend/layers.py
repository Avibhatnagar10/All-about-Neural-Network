import numpy as np
from .activations import activate, derivative


def forward(x, params, names):
    values, sums, slopes = [x], [], []
    for (w, b), name in zip(params, names):
        z = values[-1] @ w + b
        a = activate(name, z)
        sums.append(z)
        values.append(a)
        slopes.append(derivative(name, z, a))
    return values, sums, slopes

