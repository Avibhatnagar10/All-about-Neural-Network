import numpy as np
from .losses import losses


def evaluate(net,c,x,y,details=False):
    a,z,_ = net.predict(x)
    p = a[-1]
    metrics = dict(loss=losses(c.loss,y,p,z[-1]).mean())
    if c.reg:
        metrics.update(mae=np.abs(y-p).mean(), mse=metrics["loss"])
    else:
        actual, guess = ((y.argmax(1), p.argmax(1)) if c.multi else
                         (y.ravel().astype(int), (p.ravel()>=.5).astype(int)))
        k = 3 if c.multi else 2
        matrix = np.bincount(actual*k+guess,minlength=k*k).reshape(k,k)
        tp = matrix.diagonal()
        precision = tp/matrix.sum(0).clip(1)
        recall = tp/matrix.sum(1).clip(1)
        f1 = 2*tp/(matrix.sum(0)+matrix.sum(1)).clip(1)
        metrics.update(acc=(actual==guess).mean(), matrix=matrix, precision=precision.mean(),
                       recall=recall.mean(), f1=f1.mean())
    if details:
        metrics.update(pred=p, silent=[(v==0).all(axis=0) for v in a[1:]])
    return metrics

