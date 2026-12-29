import React from "react";
import {
  Frame,
  fmt,
  vec,
  set,
  useLab,
  send,
  parameters,
  get,
  valueName,
} from "./store";
import { MathLine } from "./ui";
import { ArrowRight, ArrowLeft, X } from "lucide-react";
const titles = [
  "Select a training sample",
  "Load inputs",
  "Calculate weighted sums",
  "Apply activation functions",
  "Generate prediction",
  "Compare with target",
  "Calculate loss",
  "Compute output gradients",
  "Backpropagate",
  "Calculate parameter gradients",
  "Apply optimizer update",
  "Compare predictions",
];
export function begin(s: Frame) {
  if (s.index === null) send("select", { index: 0 });
  set({ phase: 1, before: undefined });
}
export function Steps({ s }: { s: Frame }) {
  const { phase: p, before } = useLab(),
    t = s.trace;
  const output = t.a.at(-1)!,
    y = s.target;
  function next() {
    if (p === 10) {
      set({ before: s });
      send("one");
    } else set({ phase: p === 12 ? 0 : p + 1 });
  }
  return (
    <div className="steps">
      <div className="flex items-center gap-2">
        <b>{p} / 12</b>
        <strong>{titles[p - 1]}</strong>
        <button
          className="bare ml-auto"
          title="Exit steps"
          onClick={() => set({ phase: 0 })}
        >
          <X />
        </button>
      </div>
      <div className="stepContent">
        {p === 1 && (
          <>
            Use the sample arrows above. Sample {(s.index ?? 0) + 1} · [
            {vec(s.raw)}] → [{y && vec(y)}]
          </>
        )}
        {p === 2 && <>Network inputs after preprocessing · [{vec(t.a[0])}]</>}
        {(p === 3 || p === 4) &&
          t.z.map((z, i) => (
            <div key={i}>
              Layer {i + 1} · {p === 3 ? "z = a W + b" : s.names[i] + "(z)"} = [
              {vec(p === 3 ? z : t.a[i + 1])}]
            </div>
          ))}
        {p === 5 && <>Output [{vec(output, 5)}]</>}
        {p === 6 && y && (
          <>Prediction − target = [{vec(output.map((v, i) => v - y[i]))}]</>
        )}
        {p === 7 && (
          <MathLine
            tex={
              {
                BCE: "-y\\log p-(1-y)\\log(1-p)",
                CCE: "-\\sum y_i\\log p_i",
                MSE: "(p-y)^2",
              }[s.c.loss] +
              " \\approx " +
              fmt(t.loss, 6)
            }
          />
        )}
        {p === 8 && t.delta && (
          <>
            <MathLine
              tex={
                "\\partial L/\\partial z = " +
                (s.c.loss === "MSE" ? "2(p-y)f'(z)" : "p-y")
              }
            />
            [{vec(t.delta.at(-1)!)}]
          </>
        )}
        {p === 9 && (
          <>
            <MathLine
              tex={"\\delta_l=(\\delta_{l+1}W_{l+1}^T)\\odot f'(z_l)"}
            />
            {t.delta
              ?.slice(0, -1)
              .reverse()
              .map((v, i) => (
                <div key={i}>
                  Hidden {s.names.length - 1 - i} · [{vec(v)}]
                </div>
              ))}
            {s.names.length === 1 && "No hidden layers."}
          </>
        )}
        {p === 10 && <>∂L/∂w = input × δ · ∂L/∂b = δ. Parameters unchanged.</>}
        {(p === 10 || p === 11) && (
          <table>
            <thead>
              <tr>
                <th>Parameter</th>
                <th>Previous</th>
                <th>Gradient</th>
                <th>Update</th>
                <th>New</th>
              </tr>
            </thead>
            <tbody>
              {parameters(s).map((q) => {
                const v = get(s.params, q),
                  old = get((p === 11 ? before! : s).params, q);
                return (
                  <tr
                    className="click"
                    key={valueName(s, q)}
                    onClick={() => set({ pick: q })}
                  >
                    <td>{valueName(s, q)}</td>
                    <td>{fmt(old)}</td>
                    <td>{fmt(get((p === 11 ? before! : s).trace.g!, q))}</td>
                    <td>{p === 11 ? fmt(v - old) : "—"}</td>
                    <td>{p === 11 ? fmt(v) : "—"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
        {p === 12 && before && (
          <>
            [{vec(before.trace.a.at(-1)!)}] → [{vec(output)}] · Loss{" "}
            {fmt(before.trace.loss)} → {fmt(t.loss)}
          </>
        )}
      </div>
      <div className="flex gap-2">
        <button
          disabled={p <= 1 || p >= 11}
          onClick={() => set({ phase: p - 1 })}
        >
          <ArrowLeft />
          Step Backward
        </button>
        <button
          className="primary"
          onClick={next}
          disabled={p === 10 && !!before}
        >
          {p === 10
            ? "Apply Gradient Update"
            : p === 12
              ? "Finish"
              : "Step Forward"}
          <ArrowRight />
        </button>
      </div>
    </div>
  );
}
