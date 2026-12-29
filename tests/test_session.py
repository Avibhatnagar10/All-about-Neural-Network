import json
import numpy as np
import pytest
from fastapi.testclient import TestClient
from backend.api import app, advance
from backend.training import Session
from backend.schema import Config, Command, Model
from backend.losses import losses


def arrays(s):
    return np.concatenate([p.ravel() for layer in s.net.params for p in layer])


@pytest.mark.parametrize("name,loss", [
    ("XOR","BCE"), ("NAND","MSE"), ("Two Moons","BCE"),
    ("Circles","BCE"), ("Spiral","BCE"), ("Clusters","CCE"),
    ("Linear regression","MSE")
])
def test_data(name, loss):
    c = Config(dataset=name, loss=loss, inputs=3)
    s = Session(c)
    np.testing.assert_equal(s.data.x, Session(c).data.x)
    if not s.data.gate:
        np.testing.assert_allclose(s.data.x.mean(0), 0, atol=1e-10)
        assert s.snapshot()["test"] is None
        s.command(Command(op="test"))
        assert s.test is not None
    else:
        assert s.snapshot()["val"] is None
    s.train()
    assert s.test is None
    f = s.snapshot()
    a = f["trace"]["a"]
    for k, (w,b) in enumerate(s.net.params):
        np.testing.assert_allclose(a[k] @ w + b, f["trace"]["z"][k])
    np.testing.assert_allclose(f["train"]["pred"][s.index], a[-1], atol=1e-12)
    if name == "Clusters":
        np.testing.assert_allclose(f["train"]["pred"].sum(1),1)
        assert f["train"]["matrix"].sum()==len(s.data.x)


@pytest.mark.parametrize("opt", ["SGD","Adam"])
def test_step_matches_batch(opt):
    c = Config(optimizer=opt, batch=1, shuffle=False)
    a,b = Session(c),Session(c)
    for i in range(4):
        a.command(Command(op="select",index=i))
        initial = arrays(a)
        trace = a.snapshot()["trace"]
        np.testing.assert_equal(arrays(a), initial)
        a.command(Command(op="one"))
        b.command(Command(op="batch"))
        np.testing.assert_allclose(arrays(a), arrays(b))
        for k,row in enumerate(a.net.params):
            for j,new in enumerate(row):
                old = a.net.last["old"][k][j]
                g = trace["g"][k][j]
                if opt=="SGD":
                    np.testing.assert_allclose(new,old-c.rate*g)
                else:
                    m,v,mh,vh = a.net.state[k][j]
                    np.testing.assert_allclose(mh, m/(1-.9**(i+1)))
                    np.testing.assert_allclose(vh, v/(1-.999**(i+1)))
                    np.testing.assert_allclose(new, old-c.rate*mh/(np.sqrt(vh)+1e-8))


def test_reproducible_reset_and_pause():
    s = Session()
    init = arrays(s)
    s.command(Command(op="start"))
    advance(s)
    s.command(Command(op="pause"))
    paused = arrays(s)
    advance(s)
    np.testing.assert_equal(paused, arrays(s))
    assert not np.array_equal(paused,init)
    np.testing.assert_equal(init, arrays(s.command(Command(op="reset"))))


def test_import_and_edit():
    s = Session()
    s.command(Command(op="edit",source=0,target=1,value=2))
    assert s.snapshot()["trace"]["z"][0][1]==2
    model = dict(version=1,config=s.c.model_dump(),params=s.net.params)
    m = Model.model_validate_json(json.dumps(model,default=lambda x:x.tolist()))
    loaded = s.command(Command(op="import",model=m))
    np.testing.assert_equal(arrays(s),arrays(loaded))
    m.params[0][1].append(1)
    with pytest.raises(ValueError):
        s.command(Command(op="import",model=m))
    with pytest.raises(ValueError):
        Config(dataset="Clusters",loss="BCE")


def test_websocket_isolation():
    with TestClient(app) as client:
        with client.websocket_connect("/ws") as a, client.websocket_connect("/ws") as b:
            init = a.receive_json()
            b.receive_json()
            a.send_json({"op":"start"})
            assert a.receive_json()["running"]
            a.send_json({"op":"pause"})
            frame = a.receive_json()
            while frame["running"]:
                frame = a.receive_json()
            assert frame["version"]>1
            assert frame["params"]!=init["params"]
            b.send_json({"op":"predict","x":[1,0]})
            f = b.receive_json()
            assert f["params"]==init["params"]
            assert f["trace"]["a"]==init["trace"]["a"]
            assert "loss" not in f["trace"]


def test_extreme_logits_and_disabled_bias():
    z = np.array([[-10000.],[10000.]])
    np.testing.assert_equal(losses("BCE",np.array([[1.],[0.]]),None,z),[10000.,10000.])
    s = Session(Config(bias=False))
    s.train()
    assert all(not b.any() for _,b in s.net.params)


def test_walkthrough():
    s = Session()
    assert s.snapshot()["trace"]["loss"]==pytest.approx(.807195103)
    s.train(one=True)
    assert s.snapshot()["trace"]["loss"]==pytest.approx(.693805948)

