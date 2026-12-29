import React, { useState, useEffect, useRef } from "react";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  ResponsiveContainer,
} from "recharts";
import {
  Frame,
  Metrics,
  set,
  useLab,
  send,
  config,
  fmt,
  vec,
  cls,
  get,
  valueName,
  parameters,
} from "./store";
import { Row, Select } from "./ui";
import {
  Activity,
  History,
  Table2,
  Crosshair,
  ChartNoAxesCombined,
  Play,
  Pause,
} from "lucide-react";

function Chart({
  data,
}: {
  data: { epoch: number; train: number; validation?: number }[];
}) {
  return (
    <div className="chartArea">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart
          data={data}
          margin={{ top: 10, right: 14, bottom: 0, left: 0 }}
        >
          <CartesianGrid
            vertical={false}
            stroke="#29303d"
            strokeDasharray="3 4"
          />
          <XAxis
            dataKey="epoch"
            tickLine={false}
            axisLine={false}
            minTickGap={25}
            fontSize={10}
            stroke="#8d99ad"
          />
          <YAxis
            width={40}
            tickLine={false}
            axisLine={false}
            fontSize={10}
            stroke="#8d99ad"
            tickFormatter={(x) => String(+x.toPrecision(3))}
            domain={["auto", "auto"]}
          />
          <Tooltip
            labelFormatter={(x) => "Epoch " + x}
            contentStyle={{
              background: "#161d29",
              border: "1px solid #364456",
              borderRadius: 8,
            }}
          />
          {["train", "validation"].map((k, i) => (
            <Line
              key={k}
              type="linear"
              dataKey={k}
              name={i ? "Validation" : "Training"}
              dot={data.length < 3 ? { r: 3 } : false}
              stroke={i ? "#b493ff" : "#48baff"}
              strokeWidth={2}
              isAnimationActive={false}
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
function Plot({ s }: { s: Frame }) {
  const ref = useRef<HTMLCanvasElement>(null),
    [which, choose] = useState("0");
  const { phase, at } = useLab();
  useEffect(() => {
    const canvas = ref.current!,
      ctx = canvas.getContext("2d")!;
    const colors = ["#4bc0ff", "#ff9475", "#bb8afa"];
    ctx.clearRect(0, 0, 480, 300);
    if (s.grid) {
      const [lo, hi] = s.bounds;
      ctx.globalAlpha = 0.2;
      s.grid.forEach((v, i) => {
        ctx.fillStyle = colors[v];
        ctx.fillRect((i % 48) * 10, Math.floor(i / 48) * 6.25, 10, 6.35);
      });
      ctx.globalAlpha = 1;
      s.x.forEach(([x, y], i) => {
        ctx.beginPath();
        ctx.arc(
          ((x - lo[0]) / (hi[0] - lo[0])) * 480,
          ((hi[1] - y) / (hi[1] - lo[1])) * 300,
          s.gate ? 9 : 4,
          0,
          Math.PI * 2,
        );
        ctx.fillStyle = colors[cls(s.y[i])];
        ctx.fill();
        ctx.strokeStyle = s.index === i ? "white" : "#10141f";
        ctx.lineWidth = 2;
        ctx.stroke();
      });
    } else {
      const all = [...s.y.flat(), ...s.train.pred.flat()],
        lo = Math.min(...all),
        hi = Math.max(...all);
      [s.y, s.train.pred].forEach((arr, k) =>
        arr.forEach(([v], i) => {
          ctx.fillStyle = colors[k];
          ctx.fillRect(
            235 + s.x[i][0] * 110,
            290 - ((v - lo) / (hi - lo)) * 280,
            5,
            5,
          );
        }),
      );
    }
  }, [s]);
  return (
    <div>
      <h3>
        {s.grid
          ? "Decision boundary"
          : "Feature 1 · actual (blue) and predicted (orange)"}
      </h3>
      <canvas
        width="480"
        height="300"
        ref={ref}
        onClick={(e) => {
          if (!s.grid || s.gate || phase || s.running || at !== null) return;
          const r = e.currentTarget.getBoundingClientRect(),
            [lo, hi] = s.bounds;
          config(
            {
              points: [
                ...s.c.points,
                [
                  lo[0] + ((hi[0] - lo[0]) * (e.clientX - r.left)) / r.width,
                  hi[1] - ((hi[1] - lo[1]) * (e.clientY - r.top)) / r.height,
                  +which,
                ],
              ],
            },
            true,
          );
        }}
      />
      {s.grid && (
        <p>
          Class 0 blue · 1 coral{" "}
          {s.names.at(-1) === "Softmax" ? "· 2 purple" : ""} · x₁ → x₂ ↑
        </p>
      )}
      {s.grid && !s.gate && (
        <>
          <Row name="Add class">
            <Select
              value={which}
              options={s.c.loss === "CCE" ? ["0", "1", "2"] : ["0", "1"]}
              onChange={choose}
            />
          </Row>
          <p>Click to add a training point and reinitialize.</p>
        </>
      )}
    </div>
  );
}
function Outcomes({ s }: { s: Frame }) {
  const { phase, at } = useLab(),
    reg = s.train.mae != null;
  return (
    <div>
      <h3>
        <Table2 />
        {s.gate ? "Truth table" : "Training samples"}
      </h3>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              {s.x[0].map((_, i) => (
                <th key={i}>X{i + 1}</th>
              ))}
              <th>Target</th>
              <th>Prediction</th>
            </tr>
          </thead>
          <tbody>
            {s.x.map((x, i) => {
              const a = s.train.pred[i],
                y = s.y[i];
              return (
                <tr
                  key={i}
                  className={"click " + (s.index === i ? "chosen" : "")}
                  onClick={() => {
                    if (phase <= 1 && at === null) send("select", { index: i });
                  }}
                >
                  {x.map((v, j) => (
                    <td key={j}>{s.gate ? v : fmt(v, 2)}</td>
                  ))}
                  <td>{reg ? fmt(y[0], 2) : cls(y)}</td>
                  <td title={vec(a, 6)}>
                    {a.length > 1 ? cls(a) : fmt(a[0], 3)}
                    <i
                      className={reg ? "" : cls(a) === cls(y) ? "good" : "bad"}
                    />
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
function Predict({ s }: { s: Frame }) {
  const { at, phase, speed } = useLab();
  const a = s.trace.a.at(-1)!,
    reg = s.train.mae != null;
  const [x, edit] = useState(s.raw.map(String)),
    [y, target] = useState("");
  return (
    <div className="split">
      <form
        onSubmit={(e) => {
          e.preventDefault();
          send("predict", { x: x.map(Number), y: y === "" ? null : +y });
        }}
      >
        <h3>Custom input</h3>
        {x.map((v, i) => (
          <Row key={i} name={"X" + (i + 1)}>
            <input
              required
              type="number"
              step="any"
              value={v}
              onChange={(e) =>
                edit(x.map((z, j) => (i === j ? e.target.value : z)))
              }
            />
          </Row>
        ))}
        <Row name="Expected (optional)">
          <input
            type="number"
            step={reg ? "any" : 1}
            value={y}
            onChange={(e) => target(e.target.value)}
          />
        </Row>
        <button className="primary" disabled={at !== null || !!phase}>
          Trace Prediction
        </button>
      </form>
      <div>
        <h3>{s.index === null ? "Custom prediction" : "Current sample"}</h3>
        <p>Input [{vec(s.raw)}]</p>
        {s.trace.a.slice(1, -1).map((v, i) => (
          <p key={i}>
            Hidden {i + 1} [{vec(v)}]
          </p>
        ))}
        <p>Raw output [{vec(s.trace.z.at(-1)!)}]</p>
        <p>
          {reg ? "Prediction" : "Probabilities"} [
          {vec(reg || a.length > 1 ? a : [1 - a[0], a[0]])}]
        </p>
        {!reg && <strong>Class {cls(a)}</strong>}
        {s.target && (
          <>
            <p>
              Expected [{vec(s.target)}]{" "}
              {reg
                ? ""
                : cls(a) === cls(s.target)
                  ? "· Correct"
                  : "· Incorrect"}
            </p>
            <p>Error [{vec(a.map((v, i) => v - s.target![i]))}]</p>
          </>
        )}
      </div>
    </div>
  );
}
function Report({ m, title }: { m: Metrics; title: string }) {
  return (
    <div>
      <h3>{title}</h3>
      {Object.entries(m)
        .filter(([_, v]) => typeof v === "number")
        .map(([k, v]) => (
          <Row key={k} name={k === "acc" ? "Accuracy" : k.toUpperCase()}>
            {fmt(v as number)}
          </Row>
        ))}
      {m.matrix && (
        <>
          <p>
            Confusion matrix · rows actual, columns predicted · macro scores
          </p>
          <table>
            <tbody>
              {m.matrix.map((v, i) => (
                <tr key={i}>
                  {v.map((x, j) => (
                    <td key={j}>{x}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}
    </div>
  );
}
function Timeline({ s }: { s: Frame }) {
  const { history: h, at, pick, live, phase } = useLab(),
    [base, compare] = useState(0),
    [play, run] = useState(false);
  const idx = at ?? h.length - 1;
  const q = pick.l && (pick.i != null || s.c.bias) ? pick : parameters(s)[0];
  useEffect(() => {
    if (!play) return;
    if (at === null || idx >= h.length - 1) {
      run(false);
      return;
    }
    const t = setTimeout(() => set({ at: idx + 1 }), 400);
    return () => clearTimeout(t);
  }, [play, idx, at]);
  const b = h[base] || h[0];
  return (
    <div className="split">
      <div>
        <h3>
          {at === null ? "Live" : "Replay · read only"} · Epoch {s.epoch}
        </h3>
        <fieldset disabled={live!.running || !!phase}>
          <input
            aria-label="Checkpoint"
            type="range"
            min={0}
            max={h.length - 1}
            value={idx}
            onChange={(e) => {
              run(false);
              set({ at: +e.target.value });
            }}
          />
          <div className="flex gap-2">
            <button
              disabled={h.length < 2}
              onClick={() => {
                if (!play && idx === h.length - 1) set({ at: 0 });
                run(!play);
              }}
            >
              {play ? <Pause /> : <Play />}Replay
            </button>
            <button
              onClick={() => {
                run(false);
                set({ at: null });
              }}
            >
              Return live
            </button>
          </div>
          <Row name="Compare to">
            <select value={base} onChange={(e) => compare(+e.target.value)}>
              {h.map((f, i) => (
                <option key={i} value={i}>
                  #{i} · epoch {f.epoch}
                </option>
              ))}
            </select>
          </Row>
        </fieldset>
        <p>
          Loss {fmt(b.train.loss)} → {fmt(s.train.loss)}
        </p>
        <div className="scroll">
          <table>
            <tbody>
              {parameters(s).map((p) => (
                <tr
                  className="click"
                  key={valueName(s, p)}
                  onClick={() => set({ pick: p })}
                >
                  <td>{valueName(s, p)}</td>
                  <td>{fmt(get(b.params, p))}</td>
                  <td>{fmt(get(s.params, p))}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
      <div>
        <h3>{valueName(s, q)} · parameter value</h3>
        <Chart
          data={h.map((f) => ({ epoch: f.epoch, train: get(f.params, q) }))}
        />
      </div>
    </div>
  );
}
export function Results({ s }: { s: Frame }) {
  const { history: h, tab, at, phase } = useLab();
  const [metric, change] = useState("Loss");
  const key = metric === "Loss" ? "loss" : s.train.acc == null ? "mae" : "acc";
  return (
    <section className="panel results">
      <div className="tabs">
        {["Overview", "Dataset", "Predict", "Evaluate", "History"].map(
          (name, i) => {
            const Icon = [
              Activity,
              Table2,
              Crosshair,
              ChartNoAxesCombined,
              History,
            ][i];
            return (
              <button
                className={tab === name ? "active" : ""}
                key={name}
                onClick={() => set({ tab: name })}
              >
                <Icon />
                {name}
              </button>
            );
          },
        )}
      </div>
      <div className="resultBody">
        {tab === "Overview" ? (
          <div className="split">
            <div>
              <h3>
                <Activity />
                Training{" "}
                {key === "loss" ? "loss" : key === "acc" ? "accuracy" : "MAE"}
                <strong className="ml-auto">{fmt(s.train[key])}</strong>
              </h3>
              <Chart
                data={h.map((f) => ({
                  epoch: f.epoch,
                  train: f.train[key]!,
                  validation: f.val?.[key],
                }))}
              />
              <div className="flex items-center gap-2">
                <button
                  className="link"
                  onClick={() => change(metric === "Loss" ? "Score" : "Loss")}
                >
                  {metric === "Loss"
                    ? s.train.acc == null
                      ? "Show MAE"
                      : "Show accuracy"
                    : "Show loss"}
                </button>
                <small>
                  {s.val
                    ? "Blue train · Purple validation"
                    : "Truth-table accuracy " +
                      fmt(s.train.acc! * 100, 0) +
                      "%"}
                </small>
              </div>
            </div>
            <Outcomes s={s} />
          </div>
        ) : tab === "Dataset" ? (
          <div className="split">
            <Plot s={s} />
            <Outcomes s={s} />
          </div>
        ) : tab === "Predict" ? (
          <Predict key={s.c.dataset + s.c.inputs} s={s} />
        ) : tab === "History" ? (
          <Timeline s={s} />
        ) : (
          <>
            <div className="split">
              <Report
                title={s.gate ? "Truth-table metrics" : "Training"}
                m={s.train}
              />
              <div>
                {s.val && <Report title="Validation" m={s.val} />}
                <Row name="Trainable parameters">{parameters(s).length}</Row>
                <Row name="Training time">{fmt(s.duration, 3)} s</Row>
                <Row name="Epoch">{s.epoch}</Row>
                {s.val && (
                  <button
                    disabled={s.running || at !== null || !!phase}
                    onClick={() => send("test")}
                  >
                    Evaluate held-out test
                  </button>
                )}
                {s.test && <Report title="Test" m={s.test} />}
              </div>
            </div>
          </>
        )}
      </div>
    </section>
  );
}
