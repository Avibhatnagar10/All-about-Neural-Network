from .losses import output_delta


def backward(params, kind, y, values, sums, slopes):
    # Deltas keep one row per example. Average once, at each parameter.
    delta = output_delta(kind, y, values[-1], slopes[-1])
    grads, deltas = [], []
    for i in reversed(range(len(params))):
        deltas.append(delta)
        grads.append([values[i].T @ delta / len(y), delta.mean(axis=0)])
        if i:
            delta = (delta @ params[i][0].T)*slopes[i-1]
    return grads[::-1], deltas[::-1]

