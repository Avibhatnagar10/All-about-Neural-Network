import React from "react";
import { ScanEye, ArrowUpRight, PenLine, PanelRightClose } from "lucide-react";
import {
  Frame,
  Selection,
  useLab,
  set,
  get,
  fmt,
  label,
  send,
  valueName,
  parameters,
  vec,
} from "./store";
import { MathLine, Num, Row } from "./ui";

export function Update({ s, p }: { s: Frame; p: Selection }) {
  const { at, phase } = useLab();
  const v = get(s.params, p),
    last = s.last,
    k = p.l - 1;
  const prev = last && get(last.old, p),
    g = last && get(last.g, p),
    delta = prev != null ? v - prev : 0;
  const moments = last?.moments[k];
  const stats =
    p.i === undefined
      ? moments?.[1].map((a) => a[p.j])
      : moments?.[0].map((a) => a[p.i!][p.j]);
  const locked = s.running || at !== null || !!phase;
  return (
    <>
      <div className="sectionTitle">
        {p.i === undefined ? "Bias" : "Weight"} <PenLine size={13} />
      </div>
      <Row name={locked ? "Current value" : "Edit value"}>
        {locked ? (
          fmt(v, 6)
        ) : (
          <Num
            title="Parameter value"
            value={+v.toPrecision(8)}
            min={-10000}
            max={10000}
            step="any"
            onChange={(value) =>
              send("edit", { layer: k, target: p.j, source: p.i, value })
            }
          />
        )}
      </Row>
      {s.trace.g && (
        <Row name="Sample gradient">{fmt(get(s.trace.g, p), 6)}</Row>
      )}
      {last && prev != null && g != null ? (
        <>
          <h4>
            Last {last.method} update · {last.count} sample
            {last.count === 1 ? "" : "s"}
          </h4>
          <p>
            Sample IDs{" "}
            {last.ids
              .slice(0, 8)
              .map((i) => i + 1)
              .join(", ")}
            {last.ids.length > 8 ? " …" : ""} · gradients before update
          </p>
          <table>
            <thead>
              <tr>
                <th>Previous</th>
                <th>Mean ∇</th>
                <th>Change</th>
                <th>New</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>{fmt(prev, 3)}</td>
                <td>{fmt(g, 3)}</td>
                <td className={delta < 0 ? "red" : "green"}>
                  {delta > 0 ? "+" : ""}
                  {fmt(delta, 3)}
                </td>
                <td>{fmt(v, 3)}</td>
              </tr>
            </tbody>
          </table>
          {last.method === "SGD" ? (
            <MathLine
              tex={
                fmt(prev) +
                " - " +
                last.rate +
                " (" +
                fmt(g) +
                ") \\approx " +
                fmt(v)
              }
            />
          ) : (
            <>
              <MathLine
                tex={"p'=p-\\eta\\frac{\\hat m}{\\sqrt{\\hat v}+10^{-8}}"}
              />
              <p>
                Step {last.t} · β₁ 0.9 · β₂ 0.999 · η {last.rate}
              </p>
              {stats?.map((x, i) => (
                <Row
                  key={i}
                  name={
                    [
                      "First moment",
                      "Second moment",
                      "Corrected m",
                      "Corrected v",
                    ][i]
                  }
                >
                  {fmt(x, 7)}
                </Row>
              ))}
              {stats && (
                <code>
                  {fmt(prev)} − {last.rate} × {fmt(stats[2])} / (√
                  {fmt(stats[3])} + 1e−8) ≈ {fmt(v)}
                </code>
              )}
            </>
          )}
          <p>
            {Math.abs(g) < 1e-5
              ? "Almost no slope here. This batch gives little direct signal."
              : Math.abs(g) > 1
                ? "Large gradient (above 1). Check the update size."
                : delta > 0
                  ? "The optimizer increased this parameter."
                  : delta < 0
                    ? "The optimizer decreased this parameter."
                    : "This parameter stayed fixed."}
          </p>
        </>
      ) : (
        <p>Train one step to compare the old and new values.</p>
      )}
      <button className="link" onClick={() => set({ tab: "History" })}>
        View parameter history <ArrowUpRight />
      </button>
    </>
  );
}

export function Inspector({ s, close }: { s: Frame; close: () => void }) {
  const { pick: p, learn } = useLab(),
    { l, j, i } = p,
    t = s.trace,
    n = s.names.length,
    k = l - 1;
  const v = t.a[l][j],
    fn = s.names[k],
    z = t.z[k]?.[j],
    b = s.params[k]?.[1][j],
    edge = i != null;
  const inputs = t.a[k],
    w = s.params[k]?.[0].map((row) => row[j]);
  const name = (l: number, j: number) => label(l, j, n);
  const connections = (out: boolean) => (
    <>
      <h4>{out ? "Outgoing" : "Incoming"} connections</h4>
      <table>
        <thead>
          <tr>
            <th>{out ? "To" : "From"}</th>
            <th>Weight</th>
            <th>x × w</th>
            <th>Last Δ</th>
          </tr>
        </thead>
        <tbody>
          {(out ? s.params[l][0][j] : w).map((weight, h) => {
            const q = out ? { l: l + 1, j: h, i: j } : { l, j, i: h };
            return (
              <tr className="click" key={h} onClick={() => set({ pick: q })}>
                <td>{out ? name(l + 1, h) : name(k, h)}</td>
                <td className={weight < 0 ? "red" : "green"}>
                  {fmt(weight, 3)}
                </td>
                <td>{fmt(weight * (out ? v : inputs[h]), 3)}</td>
                <td>{s.last ? fmt(weight - get(s.last.old, q), 3) : "—"}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </>
  );
  return (
    <aside className="inspector panel">
      <div className="heading">
        <h2>
          <ScanEye />
          Inspector
        </h2>
        <button className="bare" title="Collapse inspector" onClick={close}>
          <PanelRightClose />
        </button>
      </div>
      <div className="inspectBody">
        <div className="idline">
          <strong>{edge ? valueName(s, p) : name(l, j)}</strong>
          <span className="pill">{edge ? "Connection" : fn || "Feature"}</span>
        </div>
        <p>
          {edge
            ? "Weight"
            : l === 0
              ? "Input layer"
              : l === n
                ? "Output layer"
                : "Hidden layer " + l + " · Neuron " + (j + 1)}{" "}
          · {s.index === null ? "Custom input" : "Sample " + (s.index + 1)}
        </p>
        {learn && (
          <p className="tip">
            {edge
              ? "A weight scales one signal. A negative weight flips its sign."
              : "Each neuron combines the signals it receives. Click a row to inspect one connection."}
          </p>
        )}
        {edge ? (
          <>
            <h4>Signal contribution</h4>
            <MathLine
              tex={
                fmt(inputs[i]) +
                " \\times (" +
                fmt(w[i]) +
                ") \\approx " +
                fmt(inputs[i] * w[i])
              }
            />
            {t.delta && (
              <>
                <MathLine
                  tex={
                    "\\frac{\\partial L}{\\partial w}=a_{prev}\\frac{\\partial L}{\\partial z}"
                  }
                />
                <code>
                  {fmt(inputs[i])} × {fmt(t.delta[k][j])} ≈ {fmt(get(t.g!, p))}
                </code>
              </>
            )}
            <Update s={s} p={p} />
          </>
        ) : (
          <>
            <div className="readout">
              <div>
                <small>{l ? "Pre-activation (z)" : "Raw input"}</small>
                <strong>{fmt(l ? z : s.raw[j])}</strong>
              </div>
              <div>
                <small>{l ? "Activation (a)" : "Network input"}</small>
                <strong>{fmt(v)}</strong>
              </div>
            </div>
            {l > 0 ? (
              <>
                <div className="sectionTitle">Weighted sum</div>
                <MathLine tex={"z = \\sum_i x_i w_i + b"} />
                <div className="numbers">
                  {inputs.map((x, h) => (
                    <div key={h}>
                      <span>x{h + 1}</span>
                      <b>{fmt(x, 3)}</b> ×{" "}
                      <b className={w[h] < 0 ? "red" : "green"}>
                        {fmt(w[h], 3)}
                      </b>{" "}
                      = <b>{fmt(x * w[h], 3)}</b>
                    </div>
                  ))}
                  <div>
                    <span>Bias</span>
                    <b>+ {fmt(b)}</b>
                  </div>
                  <div>
                    <span>Total z</span>
                    <b>{fmt(z)}</b>
                  </div>
                </div>
                <div className="sectionTitle">Activation function</div>
                <MathLine
                  tex={
                    "a = \\operatorname{" +
                    fn +
                    "}(" +
                    (fn === "Softmax" ? vec(t.z[k]) : fmt(z)) +
                    ")" +
                    (fn === "Softmax" ? "_{" + (j + 1) + "}" : "") +
                    " \\approx " +
                    fmt(v)
                  }
                />
                <Row
                  name={
                    fn === "Softmax"
                      ? "Own-logit derivative"
                      : "Derivative f′(z)"
                  }
                >
                  {fmt(t.d[k][j])}
                </Row>
                {t.delta && (
                  <Row name="Sample gradient ∂L/∂z">{fmt(t.delta[k][j])}</Row>
                )}
                {s.train.silent[k][j] && (
                  <p className="tip">
                    Zero on every training example.{" "}
                    {fn === "ReLU"
                      ? "A ReLU with no positive inputs passes no gradient. Try Leaky ReLU."
                      : "Check incoming signals."}
                  </p>
                )}
                {s.c.bias && <Update s={s} p={p} />}
                {connections(false)}
              </>
            ) : (
              <>
                <p>
                  Input = (raw − training mean) / scale. Logic gates use the raw
                  value.
                </p>
                <code>
                  ({fmt(s.raw[j])} − {fmt(s.mean[j])}) / {fmt(s.std[j])}
                </code>
              </>
            )}
            {l < n && connections(true)}
          </>
        )}
      </div>
    </aside>
  );
}
