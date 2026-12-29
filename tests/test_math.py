import numpy as np
import pytest
from backend.network import Network
from backend.gates import gate
from backend.activations import activate, derivative
from backend.gradients import backward
from backend.losses import losses


@pytest.mark.parametrize("name", ["Tanh", "Leaky ReLU", "ReLU", "Sigmoid", "Linear", "Softmax"])
def test_slope(name):
    z = np.array([-.6, .2, .4])
    a = activate(name, z)
    for i, step in enumerate(np.eye(3)*1e-6):
        diff = (activate(name, z+step)-activate(name, z-step))/2e-6
        assert derivative(name, z, a)[i] == pytest.approx(diff[i])


@pytest.mark.parametrize("kind,out,m", [("BCE","Sigmoid",1),("CCE","Softmax",3),
                                         ("MSE","Linear",1),("MSE","Sigmoid",1)])
def test_gradient(kind,out,m):
    x,y = gate("XOR")
    if m == 3:
        y = np.eye(m)[[0,1,2,0]]
    net = Network([2,3,m], ["Tanh",out], kind)
    def loss():
        a,z,_ = net.predict(x)
        return losses(kind,y,a[-1],z[-1]).mean()
    grads,_ = backward(net.params,kind,y,*net.predict(x))
    for layer,g in zip(net.params,grads):
        for p,dp in zip(layer,g):
            for i in np.ndindex(p.shape):
                old = p[i]
                p[i] = old+1e-6
                high = loss()
                p[i] = old-1e-6
                low = loss()
                p[i] = old
                assert dp[i] == pytest.approx((high-low)/2e-6,abs=1e-8)


@pytest.mark.parametrize("name", ["AND","OR","XOR","linear"])
def test_learning(name):
    x,y = gate("XOR" if name=="linear" else name)
    net = Network([2,4,1], ["Tanh","Sigmoid"]) if name=="XOR" else Network([2,1],["Sigmoid"])
    for _ in range(3000):
        net.step(x,y)
    p = net.predict(x)[0][-1]
    print(name,p.ravel())
    assert bool(((p>=.5)==y).all()) == (name!="linear")

