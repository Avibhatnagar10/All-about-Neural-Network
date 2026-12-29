import React, { useState, useEffect } from "react";
import {
  Line,
  LineChart,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  ReferenceLine,
} from "recharts";
import { motion } from "framer-motion";
import { BookOpen, X } from "lucide-react";
import {
  Frame,
  Config,
  set,
  useLab,
  dataset,
  functions,
  fmt,
  vec,
  send,
  config,
  cls,
} from "./store";
import { Select, MathLine, Row } from "./ui";

const notes: Record<string, string[]> = {
  Sigmoid: [
    "1/(1+e^{-x})",
    "(0, 1)",
    "Compress a score into a binary probability. Smooth and bounded, but the tails saturate. Near 0 or 1 the derivative becomes tiny.",
  ],
  Tanh: [
    "(e^x-e^{-x})/(e^x+e^{-x})",
    "(−1, 1)",
    "A centered S curve for hidden layers. Negative signals survive, but both tails saturate. Multiplying many small derivatives makes early gradients vanish.",
  ],
  ReLU: [
    "\\max(0,x)",
    "[0, ∞)",
    "A fast hidden gate. Positive inputs have slope 1. A unit stuck below zero cannot receive a correction through its slope. This is a dying ReLU.",
  ],
  "Leaky ReLU": [
    "\\max(0.01x,x)",
    "All real numbers",
    "A hidden gate with a small negative-side slope. It can recover where ReLU stops, though a slope of 0.01 still weakens the gradient.",
  ],
  Linear: [
    "x",
    "All real numbers",
    "Useful for unbounded regression. Stacking linear layers still gives one affine map. A straight boundary cannot separate opposite XOR corners.",
  ],
  Softmax: [
    "p_i=e^{z_i}/\\sum_j e^{z_j}",
    "Each (0, 1), sum 1",
    "Use for mutually exclusive classes. Increasing one logit reduces the others’ shares. Extreme gaps saturate. Graph shows class 1 versus its own logit, holding the other two fixed. Off-diagonal derivatives are −pᵢpⱼ.",
  ],
};
function Lab({ s }: { s: Frame }) {
  const [fn, choose] = useState(s.names[0]),
    [z, adjust] = useState([1, 0, -1]);
  const [tex, range, note] = notes[fn],
    soft = fn === "Softmax";
  function point(x: number) {
    const y = soft
      ? 1 / (1 + Math.exp(z[1] - x) + Math.exp(z[2] - x))
      : fn === "Tanh"
        ? Math.tanh(x)
        : fn === "Sigmoid"
          ? 1 / (1 + Math.exp(-x))
          : fn === "Linear"
            ? x
            : Math.max(x, fn === "ReLU" ? 0 : 0.01 * x);
    const d =
      soft || fn === "Sigmoid"
        ? y * (1 - y)
        : fn === "Tanh"
          ? 1 - y * y
          : fn === "Linear" || x > 0
            ? 1
            : fn === "ReLU"
              ? 0
              : 0.01;
    return { x, y, d };
  }
  const { y, d } = point(z[0]),
    { at, phase } = useLab();
  return (
    <>
      <p>
        Nonlinearity lets the network bend a decision boundary. Try switching
        from Linear to Tanh and look at the changing slope.
      </p>
      <Select
        options={[...functions, "Softmax"]}
        value={fn}
        onChange={choose}
      />
      <MathLine tex={tex} />
      <p>
        {note} Range · {range}
      </p>
      <ResponsiveContainer width="100%" height={235}>
        <LineChart
          data={Array.from({ length: 201 }, (_, i) => point((i - 100) / 10))}
        >
          <CartesianGrid stroke="#272e40" />
          <XAxis dataKey="x" type="number" domain={[-10, 10]} />
          <YAxis />
          <Tooltip contentStyle={{ background: "#161d29" }} />
          <ReferenceLine x={z[0]} stroke="#eee" />
          <Line
            name="Output"
            dataKey="y"
            dot={false}
            stroke="#4cbfff"
            isAnimationActive={false}
          />
          <Line
            name="Derivative"
            dataKey="d"
            dot={false}
            stroke="#b08aff"
            isAnimationActive={false}
          />
        </LineChart>
      </ResponsiveContainer>
      {z.slice(0, soft ? 3 : 1).map((v, i) => (
        <label key={i}>
          {soft ? "Logit " + (i + 1) : "Input"} · {v}
          <input
            type="range"
            min="-10"
            max="10"
            step=".1"
            value={v}
            onChange={(e) =>
              adjust(z.map((x, j) => (j === i ? +e.target.value : x)))
            }
          />
        </label>
      ))}
      <div className="readout">
        <div>
          <small>Output</small>
          <strong>{fmt(y)}</strong>
        </div>
        <div>
          <small>Derivative</small>
          <strong>{fmt(d)}</strong>
        </div>
      </div>
      {soft ? (
        z.map((v, i) => (
          <Row key={i} name={"Class " + (i + 1)}>
            {fmt(
              (100 * Math.exp(v)) / z.reduce((a, b) => a + Math.exp(b), 0),
              2,
            )}
            %
          </Row>
        ))
      ) : (
        <button
          disabled={!s.c.layers.length || s.running || at !== null || !!phase}
          onClick={() => {
            config({ layers: s.c.layers.map((l) => ({ ...l, fn })) }, true);
            set({ modal: "" });
          }}
        >
          Apply to hidden layers and reset
        </button>
      )}
    </>
  );
}

type Lesson = [string, string, string, Partial<Config>];
const lessons: Lesson[] = [
  [
    "How one neuron learns AND",
    "Learn to require two positive inputs.",
    "Train and compare [1,0] with [1,1]. A negative bias can keep a single input below threshold.",
    { dataset: "AND", layers: [] },
  ],
  [
    "The XOR limit",
    "Test one linear decision boundary.",
    "Train and count errors. A sigmoid threshold still cuts the plane along a line. Opposite corners need different regions.",
    { layers: [] },
  ],
  [
    "Solve XOR",
    "Create curved features with Tanh.",
    "Train for 3,000 epochs. Select a hidden unit and compare opposite corners. Different nonlinear responses let the output separate them.",
    {},
  ],
  [
    "Disable bias",
    "Pin the boundary to the origin.",
    "Train AND. At [0,0] the logit stays zero, so the ≥ 0.5 rule returns 1. Enable biases and repeat.",
    { dataset: "AND", layers: [], bias: false },
  ],
  [
    "Start at zero",
    "See why symmetry matters.",
    "Train and inspect two hidden units. Equal weights give equal gradients. With balanced XOR and Tanh the full batch cancels at zero.",
    { init: "Zero" },
  ],
  [
    "Sigmoid, Tanh and ReLU",
    "Compare hidden slopes.",
    "Train, note loss, then change the hidden activation and retrain. The same Xavier weights isolate the effect of saturation or inactive units.",
    { layers: [{ n: 4, fn: "Sigmoid" }] },
  ],
  [
    "Excessive learning rate",
    "Watch for overshooting.",
    "Train and inspect the loss curve for jumps. Reset and repeat at 0.1. Large updates may skip a low point.",
    { rate: 20 },
  ],
  [
    "Overfit noisy data",
    "Look for a gap between training and validation.",
    "Train and watch both curves. Extra capacity can fit noise while validation worsens. Compare an earlier checkpoint.",
    {
      dataset: "Two Moons",
      samples: 90,
      noise: 0.36,
      layers: [
        { n: 16, fn: "Tanh" },
        { n: 16, fn: "Tanh" },
      ],
      optimizer: "Adam",
      rate: 0.02,
      batch: 16,
      epochs: 800,
    },
  ],
  [
    "Vanishing gradients",
    "Follow the gradient back through depth.",
    "Inspect the first and last hidden gradients on the same sample. Repeated small sigmoid slopes often weaken the earliest signal.",
    { layers: Array.from({ length: 5 }, () => ({ n: 4, fn: "Sigmoid" })) },
  ],
  [
    "SGD versus Adam",
    "Compare update rules.",
    "Train for 300 epochs, record loss, reset and switch to Adam. Compare the same epoch and learning rate. Adam scales steps using past gradients.",
    { epochs: 300, rate: 0.03 },
  ],
];
function launch(i: number) {
  const patch = lessons[i][3];
  const c: Config = {
    dataset: "XOR",
    layers: [{ n: 4, fn: "Tanh" }],
    bias: true,
    loss: "BCE",
    optimizer: "SGD",
    seed: 42,
    init: "Xavier",
    rate: 0.1,
    epochs: 3000,
    batch: 4,
    shuffle: true,
    samples: 240,
    noise: 0.12,
    validation: 0.2,
    points: [],
    inputs: 1,
    ...patch,
  };
  send("reset", { config: c });
  set({ experiment: i, modal: "", tab: "Overview" });
}
export function Observation({ s }: { s: Frame }) {
  const { history, experiment, at } = useLab();
  const h = history.slice(0, (at ?? history.length - 1) + 1),
    old = h.at(-4);
  let text = "Train to compare the current loss with initialization.";
  if (h.length > 1)
    text =
      "Loss " +
      fmt(h[0].train.loss) +
      " → " +
      fmt(s.train.loss) +
      ". " +
      (s.train.loss < h[0].train.loss
        ? "The current predictions fit training targets better on average."
        : "No improvement in training loss yet.");
  if (
    old &&
    h.slice(-3).every((v, i) => v.train.loss > h[h.length - 4 + i].train.loss)
  )
    text += " Three recorded increases. The rate may be too high.";
  if (
    old?.val &&
    s.val &&
    old.train.loss > s.train.loss &&
    old.val.loss < s.val.loss
  )
    text +=
      " Training improved while validation worsened over three checkpoints. Possible overfitting.";
  const a = s.trace.delta;
  if (experiment === 8 && a)
    text +=
      " Mean |δ| by layer: " +
      vec(
        a.map((v) => v.reduce((sum, x) => sum + Math.abs(x), 0) / v.length),
        6,
      );
  if (s.gate)
    text += " " + Math.round(s.train.acc! * 4) + "/4 truth-table rows correct.";
  if (experiment >= 0 && s.last) {
    const p = s.train.pred.map((a) => a[0]),
      w = s.params[0][0][0];
    const insights = [
      "The output bias is " +
        fmt(s.params.at(-1)![1][0]) +
        ". Compare p(1,0) = " +
        fmt(p[2]) +
        " and p(1,1) = " +
        fmt(p[3]) +
        " against 0.5.",
      "The positive corners score " +
        fmt(p[1]) +
        " and " +
        fmt(p[2]) +
        ". One affine score cannot place both above threshold and both negatives below.",
      "Minimum positive score " +
        fmt(Math.min(p[1], p[2])) +
        ". Maximum negative score " +
        fmt(Math.max(p[0], p[3])) +
        ". " +
        (s.train.acc === 1
          ? "The hidden features separated the classes."
          : "The four corners are not yet separated at 0.5."),
      "At the origin p = " +
        fmt(p[0]) +
        ". " +
        (s.c.bias
          ? "Bias lets this score move."
          : "Zero input forces a zero logit and a positive tie."),
      "Spread of first-input weights = " +
        fmt(Math.max(...w) - Math.min(...w)) +
        ". Zero spread means these weights are identical.",
      s.names[0] +
        " · first layer slopes [" +
        vec(s.trace.d[0]) +
        "]. Small slopes weaken the signal.",
      "Largest recorded loss = " +
        fmt(Math.max(...h.map((f) => f.train.loss))) +
        ". Compare with initialization to assess stability.",
      "Validation minus training loss = " +
        fmt((s.val?.loss ?? 0) - s.train.loss) +
        ". A widening positive gap can indicate memorization.",
      "Compare the first gradient magnitude above with the last one.",
      s.last.method +
        " · first weight changed by " +
        fmt(w[0] - s.last.old[0][0][0][0], 6) +
        ". " +
        (s.last.method === "Adam"
          ? "Adam rescales the slope using past moments."
          : "SGD scales the current gradient by the learning rate."),
    ];
    text += " " + insights[experiment];
  }
  return (
    <div className="tip">
      {experiment >= 0 && (
        <>
          <button
            className="bare float-right"
            onClick={() => set({ experiment: -1 })}
          >
            <X />
          </button>
          <b>{lessons[experiment][0]}</b>
          <p>{lessons[experiment][2]}</p>
        </>
      )}
      {text}
    </div>
  );
}
function Guide({ s }: { s: Frame }) {
  const c = s.c,
    t = s.trace;
  const terms = [
    [
      "Neuron",
      "A calculator that combines signals. Change a weight to change its output.",
      "First computed output " + fmt(t.a[1][0]),
      "a=f(z)",
    ],
    [
      "Weight",
      "A volume control on one input. Negative values reverse the signal.",
      "First weight " + fmt(s.params[0][0][0][0]),
      "x_i w_i",
    ],
    [
      "Bias",
      "An offset like a threshold adjustment. Increase it to raise the sum.",
      "First bias " + fmt(s.params[0][1][0]),
      "z=\\sum x_iw_i+b",
    ],
    [
      "Hidden layer",
      "Intermediate features like detectors for corners. Extra layers can combine more features.",
      c.layers.length + " hidden layers",
    ],
    [
      "Activation function",
      "A rule that bends or passes a signal. Use the lab to change the slope.",
      s.names.join(" → "),
    ],
    [
      "Forward propagation",
      "Pass inputs through each layer in order. Change samples to see a new result.",
      vec(s.raw) + " → " + vec(t.a.at(-1)!),
    ],
    [
      "Backpropagation",
      "Work from the loss back to assign responsibility. More small slopes can shrink the signal.",
      "First δ " + fmt(t.delta?.[0][0]),
      "\\delta_l=(\\delta_{l+1} W_{l+1}^T)\\odot f'(z_l)",
    ],
    [
      "Epoch",
      "One pass through training data. More passes give more chances to learn.",
      s.epoch + " of " + c.epochs,
    ],
    [
      "Batch",
      "Examples averaged before an update. Larger groups can reduce noise.",
      "Up to " + Math.min(c.batch, s.x.length) + " examples",
    ],
    [
      "Learning rate",
      "Step size down a slope. A large step can jump past the minimum.",
      "η = " + c.rate,
    ],
    [
      "Gradient",
      "Local slope of loss. Positive means a small increase raises loss to first order.",
      "First sample-specific weight gradient " + fmt(t.g?.[0][0][0][0]),
    ],
    [
      "Loss function",
      "A penalty for errors. BCE scores binary probabilities, CCE scores class distributions and MSE squares errors. Changing it changes the slope.",
      c.loss + " = " + fmt(s.train.loss),
    ],
    [
      "Gradient descent",
      "Walk downhill by subtracting the slope times the learning rate. Smaller steps move more slowly.",
      "Optimizer " + c.optimizer,
      "p'=p-\\eta\\nabla_p L",
    ],
    [
      "Optimizer",
      "The update rule. SGD uses the current slope. Adam also remembers past gradients and their squares.",
      c.optimizer + " · step " + (s.last?.t ?? 0),
    ],
    [
      "Underfitting",
      "Missing the pattern even on training data. Try more epochs or hidden units.",
      "Training loss " + fmt(s.train.loss),
    ],
    [
      "Overfitting",
      "Memorizing noise. If training improves while validation worsens, try fewer epochs.",
      "Training / validation " + fmt(s.train.loss) + " / " + fmt(s.val?.loss),
    ],
    [
      "Validation",
      "A separate practice exam. Increasing its share leaves fewer training samples.",
      s.gate
        ? "No independent validation on gates"
        : c.validation * 100 + "% requested",
    ],
    [
      "Generalization",
      "Performance on fresh examples. Compare final test performance after choosing settings.",
      s.gate ? "Four known cases only" : "Held-out loss " + fmt(s.test?.loss),
    ],
    [
      "Precision, recall and F1",
      "Precision asks how many positive guesses were right. Recall asks how many positives were found. F1 balances both. We average over classes. Changing the model can trade one for another.",
      s.train.matrix
        ? vec([s.train.precision!, s.train.recall!, s.train.f1!])
        : "Regression uses mean absolute and squared errors.",
    ],
  ];
  return (
    <>
      {terms.map(([name, desc, val, tex]) => (
        <div key={name} className="card">
          <h3>{name}</h3>
          <p>{desc}</p>
          <code>{val}</code>
          {tex && <MathLine tex={tex} />}
        </div>
      ))}
    </>
  );
}
export function Learn({ s }: { s: Frame }) {
  const { modal, phase, at } = useLab();
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.key === "Escape") set({ modal: "" });
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, []);
  if (!modal) return null;
  return (
    <div className="overlay" onClick={() => set({ modal: "" })}>
      <motion.div
        role="dialog"
        aria-label={modal}
        initial={{ opacity: 0, y: 15 }}
        animate={{ opacity: 1, y: 0 }}
        className="modal"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="heading">
          <h2>
            <BookOpen />
            {modal}
          </h2>
          <button title="Close" onClick={() => set({ modal: "" })}>
            <X />
          </button>
        </div>
        <div className="modalBody">
          {modal === "Guide" ? (
            <Guide s={s} />
          ) : modal === "Activation Lab" ? (
            <Lab s={s} />
          ) : (
            <>
              <p>
                Launching resets the workspace to a reproducible, untrained
                model. Pause and exit step mode or replay first.
              </p>
              {lessons.map(([name, goal, desc, c], i) => (
                <div className="card" key={name}>
                  <h3>
                    {i + 1}. {name}
                  </h3>
                  <strong>{goal}</strong>
                  <p>{desc}</p>
                  <button
                    disabled={!!phase || s.running || at !== null}
                    onClick={() => launch(i)}
                  >
                    Launch · {c.dataset || "XOR"}
                  </button>
                </div>
              ))}
            </>
          )}
        </div>
      </motion.div>
    </div>
  );
}
