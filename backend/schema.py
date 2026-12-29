from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator
from .gates import GATES


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Layer(Strict):
    n: int = Field(4, ge=1, le=16)
    fn: Literal["Tanh", "Sigmoid", "ReLU", "Leaky ReLU", "Linear"] = "Tanh"


class Config(Strict):
    dataset: Literal["AND","XOR","OR","NAND","Linear regression","Two Moons",
                     "Circles","Spiral","Clusters"] = "XOR"
    layers: list[Layer] = Field(default=[Layer()], max_length=5)
    seed: int = Field(42, ge=0, le=2**32-1)
    init: Literal["Random","He","Xavier","Zero"] = "Xavier"
    bias: bool = True
    loss: Literal["MSE","BCE","CCE"] = "BCE"
    rate: float = Field(.1, gt=0, le=100)
    epochs: int = Field(3000, ge=1, le=100000)
    batch: int = Field(4, ge=1, le=4096)
    optimizer: Literal["Adam","SGD"] = "SGD"
    shuffle: bool = True
    samples: int = Field(240, ge=40, le=2000)
    noise: float = Field(.12, ge=0, le=1)
    validation: float = Field(.2, ge=.1, le=.4)
    points: list[list[float]] = Field(default=[], max_length=200)
    inputs: int = Field(1, ge=1, le=8)

    @property
    def width(self):
        return self.inputs if self.reg else 2

    @property
    def reg(self):
        return self.dataset == "Linear regression"

    @property
    def multi(self):
        return self.dataset == "Clusters"

    @model_validator(mode="after")
    def check_task(self):
        allowed = ["MSE"] if self.reg else ["CCE"] if self.multi else ["BCE","MSE"]
        if self.loss not in allowed:
            raise ValueError("Incompatible task and loss")
        for p in self.points:
            if (self.reg or self.dataset in GATES or len(p)!=3 or
                    max(map(abs,p))>100 or p[2] not in range(3 if self.multi else 2)):
                raise ValueError("Invalid training point")
        return self


class Model(Strict):
    version: Literal[1]
    config: Config
    params: list[tuple[list[list[float]],list[float]]]


class Command(Strict):
    op: Literal["start","pause","reset","weights","configure","batch","epoch","one",
                "select","predict","test","edit","import","cancel"]
    config: Config | None = None
    model: Model | None = None
    x: list[float] | None = None
    y: float | None = None
    index: int = Field(0, ge=0)
    layer: int = Field(0, ge=0)
    source: int | None = Field(None, ge=0)
    target: int = Field(0, ge=0)
    value: float = Field(0, ge=-10000, le=10000)

