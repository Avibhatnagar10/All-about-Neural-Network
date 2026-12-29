import numpy as np

X = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
GATES = {"XOR": [0, 1, 1, 0], "AND": [0, 0, 0, 1],
         "OR": [0, 1, 1, 1], "NAND": [1, 1, 1, 0]}


def gate(name):
    return X.copy(), np.array(GATES[name], dtype=float)[:, None]

