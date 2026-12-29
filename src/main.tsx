import React, { useState, useRef } from "react";
import { createRoot } from "react-dom/client";
import { motion } from "framer-motion";
import {
  Layers,
  Database,
  RotateCcw,
  BookOpen,
  FlaskConical,
  Play,
  Pause,
  StepForward,
  ChevronDown,
  Minus,
  Plus,
  SlidersHorizontal,
  Settings2,
  PanelRightOpen,
  PanelLeftClose,
  PanelLeftOpen,
  Trash2,
  Download,
  Upload,
  Square,
  Waypoints,
  BrainCircuit,
  ChartSpline,
} from "lucide-react";
import {
  config,
  dataset,
  datasets,
  Frame,
  functions,
  useLab,
  set,
  send,
  notify,
  fmt,
  parameters,
} from "./store";
import { Select, Num, Row, Toggle } from "./ui";
import { Inspector } from "./Inspector";
import { Network } from "./Network";
import { Steps, begin } from "./Steps";
import { Results } from "./Results";
import { Learn, Observation } from "./Learn";
import "katex/dist/katex.min.css";
import "./style.css";

function Sidebar({ s, close }: { s: Frame; close: () => void }) {
  const c = s.c,
    { at, phase, speed } = useLab();
  const file = useRef<HTMLInputElement>(null);
  function layer(i: number, patch: Partial<ConfigLayer>) {
    config(
      { layers: c.layers.map((v, j) => (i === j ? { ...v, ...patch } : v)) },
      true,
    );
  }
  type ConfigLayer = (typeof c.layers)[number];
  function number(
    key:
      | "seed"
      | "rate"
      | "batch"
      | "epochs"
      | "noise"
      | "samples"
      | "validation"
      | "inputs",
    name: string,
    min: number,
    max: number,
    step: number | string = 1,
    reset = false,
  ) {
    return (
      <Row name={name}>
        <Num
          title={name}
          value={c[key]}
          min={min}
          max={max}
          step={step}
          onChange={(v) => config({ [key]: v }, reset)}
        />
      </Row>
    );
  }
  return (
    <aside className="panel sidebar">
      <div className="heading">
        <h2>
          <SlidersHorizontal />
          Configuration
        </h2>
        <button className="bare" title="Collapse configuration" onClick={close}>
          <PanelLeftClose />
        </button>
      </div>
      <fieldset disabled={s.running || at !== null || !!phase}>
        <div className="blockSection">
          <h3>
            <Layers />
            Architecture{" "}
            <small className="ml-auto">{parameters(s).length} params</small>
          </h3>
          <div className="layer">
            <i />
            {"Input layer"}
            <span>{s.x[0].length} inputs</span>
          </div>
          {c.layers.map(({ n, fn }, i) => (
            <div className="hiddenLayer" key={i}>
              <div className="layer">
                <i />
                Hidden {i + 1}
                <div className="counter">
                  <button
                    title="Decrease neurons"
                    disabled={n === 1}
                    onClick={() => layer(i, { n: n - 1 })}
                  >
                    <Minus />
                  </button>
                  {n}
                  <button
                    title="Increase neurons"
                    disabled={n === 16}
                    onClick={() => layer(i, { n: n + 1 })}
                  >
                    <Plus />
                  </button>
                </div>
                <button
                  className="bare"
                  title="Remove hidden layer"
                  onClick={() =>
                    config({ layers: c.layers.filter((_, j) => j !== i) }, true)
                  }
                >
                  <Trash2 />
                </button>
              </div>
              <Select
                title={"Hidden " + (i + 1) + " activation"}
                value={fn}
                options={functions}
                onChange={(fn) => layer(i, { fn })}
              />
            </div>
          ))}
          <button
            className="add"
            disabled={c.layers.length >= 5}
            onClick={() =>
              config({ layers: [...c.layers, { n: 4, fn: "Tanh" }] }, true)
            }
          >
            <Plus />
            Add hidden layer
          </button>
          <div className="layer output">
            <i />
            Output layer
            <span>
              {s.params.at(-1)![1].length} · {s.names.at(-1)}
            </span>
          </div>
        </div>
        <div className="blockSection">
          <h3>
            <Settings2 />
            Training
          </h3>
          <Row name="Optimizer">
            <Select
              title="Optimizer"
              value={c.optimizer}
              options={["SGD", "Adam"]}
              onChange={(optimizer) => config({ optimizer })}
            />
          </Row>
          {number("rate", "Learning rate", 0.00000001, 100, "any")}
          {number("epochs", "Epochs", 1, 100000)}
          {number("batch", "Batch size", 1, 4096)}
          <Row name="Loss function">
            <Select
              title="Loss function"
              value={c.loss}
              options={
                s.train.acc != null && c.loss !== "CCE"
                  ? ["BCE", "MSE"]
                  : [c.loss]
              }
              onChange={(loss) => config({ loss }, true)}
            />
          </Row>
          <Row name="Initialization">
            <Select
              title="Initialization"
              value={c.init}
              options={["Xavier", "He", "Zero", "Random"]}
              onChange={(init) => config({ init }, true)}
            />
          </Row>
          {number("seed", "Random seed", 0, 4294967295, 1, true)}
          <Row name="Shuffle data">
            <Toggle
              name="Shuffle"
              on={c.shuffle}
              change={() => config({ shuffle: !c.shuffle })}
            />
          </Row>
          <Row name="Use biases">
            <Toggle
              name="Biases enabled"
              on={c.bias}
              change={() => config({ bias: !c.bias }, true)}
            />
          </Row>
          <Row name="Animation speed">
            <Select
              value={speed + "×"}
              options={["0.5×", "1×", "2×", "4×"]}
              onChange={(x) => set({ speed: parseFloat(x) })}
            />
          </Row>
        </div>
        <details open={!s.gate}>
          <summary>Dataset settings</summary>
          {s.gate ? (
            <p>
              Four fixed combinations. Select a different dataset above for
              noise and split controls.
            </p>
          ) : (
            <>
              {c.dataset === "Linear regression" &&
                number("inputs", "Input features", 1, 8, 1, true)}
              {number("samples", "Samples", 40, 2000, 1, true)}
              {number("noise", "Noise", 0, 1, "any", true)}
              {number("validation", "Validation share", 0.1, 0.4, 0.01, true)}
              <p>
                15% held out for explicit testing. Changing data resets
                training.
              </p>
            </>
          )}
        </details>
        <div className="blockSection actions">
          <button onClick={() => send("reset")}>Initialize Network</button>
          <button onClick={() => send("weights")}>Reset Weights</button>
          <button onClick={() => file.current?.click()}>
            <Upload />
            Import JSON
          </button>
          <input
            hidden
            ref={file}
            type="file"
            accept=".json"
            onChange={async (e) => {
              const f = e.target.files?.[0];
              e.target.value = "";
              if (!f) return;
              try {
                if (f.size > 2000000) throw Error();
                send("import", { model: JSON.parse(await f.text()) });
                set({ experiment: -1 });
              } catch {
                notify("Invalid JSON or file over 2 MB");
              }
            }}
          />
        </div>
      </fieldset>
      <button
        className="export"
        onClick={() => {
          const a = document.createElement("a");
          a.href = URL.createObjectURL(
            new Blob(
              [
                JSON.stringify(
                  { version: 1, config: s.c, params: s.params },
                  null,
                  2,
                ),
              ],
              { type: "application/json" },
            ),
          );
          a.download = "NeuroLab-" + s.c.dataset + ".json";
          a.click();
          setTimeout(() => URL.revokeObjectURL(a.href), 5000);
        }}
      >
        <Download />
        Export JSON
      </button>
    </aside>
  );
}
function Controls({ s }: { s: Frame }) {
  const { phase, at } = useLab(),
    [open, toggle] = useState(false);
  if (at !== null)
    return (
      <div className="controls">
        Replay · epoch {s.epoch}
        <button onClick={() => set({ at: null })}>Return live</button>
      </div>
    );
  if (phase) return <Steps s={s} />;
  const end = s.epoch >= s.c.epochs;
  return (
    <div className="controls">
      <button
        className="primary"
        onClick={() => {
          if (!s.running && end)
            config({ epochs: Math.min(100000, s.epoch + s.c.epochs) });
          send(s.running ? "pause" : "start");
        }}
        disabled={!s.running && s.epoch >= 100000}
      >
        {s.running ? (
          <Pause fill="currentColor" />
        ) : (
          <Play fill="currentColor" />
        )}
        {s.running
          ? "Pause Training"
          : end
            ? "Train More"
            : s.epoch || s.cursor
              ? "Resume Training"
              : "Start Training"}
      </button>
      <button
        title="Apply one mini-batch update"
        disabled={s.running}
        onClick={() => send("batch")}
      >
        <StepForward />
        Train One Step
      </button>
      <button title="More training controls" onClick={() => toggle(!open)}>
        <ChevronDown />
      </button>
      {open && (
        <div className="popover training">
          {["epoch", "batch", "one", "cancel"].map((op, i) => (
            <button
              key={op}
              disabled={s.running && op !== "cancel"}
              onClick={() => {
                send(op);
                toggle(false);
              }}
            >
              {
                [
                  "Train One Epoch",
                  "Train One Batch",
                  "Train One Sample",
                  "Cancel Training",
                ][i]
              }
            </button>
          ))}
        </div>
      )}
      <button className="walk" disabled={s.running} onClick={() => begin(s)}>
        <Waypoints />
        Step Mode
      </button>
    </div>
  );
}
function App() {
  const { live, at, history, notice, offline, learn, phase, experiment } =
    useLab();
  const [left, L] = useState(true),
    [right, R] = useState(true);
  const s = at === null ? live : history[at];
  if (offline || !s)
    return (
      <div className="loading">
        <BrainCircuit />
        {offline
          ? "Connection closed. Start the Python server, then reload."
          : "Connecting to NeuroLab…"}
      </div>
    );
  const locked = s.running || at !== null || !!phase;
  const status =
    at !== null
      ? "Replay"
      : phase
        ? "Step mode"
        : s.running
          ? "Training"
          : s.epoch >= s.c.epochs
            ? "Complete"
            : s.epoch || s.last
              ? "Paused"
              : "Ready";
  return (
    <>
      <header>
        <div className="brand">
          <svg viewBox="0 0 36 36" width="35" height="35">
            <path
              stroke="#45c0ff"
              strokeWidth="2"
              fill="none"
              d="M5 10L18 3L31 10V26L18 33L5 26ZM5 10L18 18L31 10M18 18V33M5 26L18 18L31 26"
            />
          </svg>
          Neuro<span>Lab</span>
        </div>
        <fieldset disabled={locked} className="dataset">
          <Database />
          <Select
            title="Dataset"
            options={datasets.map((x, i) => (i < 4 ? x + " Gate" : x))}
            value={s.c.dataset + (s.gate ? " Gate" : "")}
            onChange={(v) => {
              set({ experiment: -1 });
              config(dataset(v.replace(" Gate", "")), true);
            }}
          />
        </fieldset>
        <div className="status">
          <i />
          {status}
        </div>
        <div className="epoch">
          Epoch <b>{s.epoch.toLocaleString()}</b> /{" "}
          {s.c.epochs.toLocaleString()}
        </div>
        <button
          className="bare reset"
          disabled={at !== null}
          onClick={() => {
            set({ phase: 0 });
            send("reset");
          }}
        >
          <RotateCcw />
          Reset
        </button>
        <button onClick={() => set({ modal: "Experiments" })}>
          <FlaskConical />
          Experiments
        </button>
        <div className="learn">
          <BookOpen />
          Learn Mode
          <Toggle
            name="Learn Mode"
            on={learn}
            change={() => set({ learn: !learn, modal: learn ? "" : "Guide" })}
          />
        </div>
      </header>
      <main>
        {left ? (
          <Sidebar s={s} close={() => L(false)} />
        ) : (
          <button
            className="rail"
            title="Show configuration"
            onClick={() => L(true)}
          >
            <PanelLeftOpen />
          </button>
        )}
        <div className="middle">
          <div className="panel work">
            <Network s={s} />
            <Controls s={s} />
          </div>
          {(learn || experiment >= 0) && <Observation s={s} />}
          <Results s={s} />
        </div>
        {right ? (
          <div className="right">
            <Inspector s={s} close={() => R(false)} />
            <button
              className="labButton"
              onClick={() => set({ modal: "Activation Lab" })}
            >
              <ChartSpline />
              Activation Lab <span>↗</span>
            </button>
            {learn && (
              <button onClick={() => set({ modal: "Guide" })}>
                <BookOpen />
                Learning guide
              </button>
            )}
          </div>
        ) : (
          <button
            className="rail"
            title="Show inspector"
            onClick={() => R(true)}
          >
            <PanelRightOpen />
          </button>
        )}
      </main>
      <Learn s={s} />
      {notice && (
        <motion.div
          className="toast"
          initial={{ opacity: 0, y: 12 }}
          animate={{ opacity: 1, y: 0 }}
        >
          {notice}
        </motion.div>
      )}
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
