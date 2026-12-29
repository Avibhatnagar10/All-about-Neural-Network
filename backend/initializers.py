import numpy as np


def weights(rng, n, m, method):
    if method == "Xavier":
        limit = np.sqrt(6/(n+m))
        return rng.uniform(-limit, limit, (n, m))
    scale = {"He": np.sqrt(2/n), "Random": .1, "Zero": 0}[method]
    return rng.normal(size=(n, m))*scale

