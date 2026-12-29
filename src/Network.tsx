import React, { useEffect, useRef, useState } from "react";
import * as d3 from "d3";
import {
  Maximize,
  Minus,
  Plus,
  Settings2,
  Workflow,
  Scan,
  ChevronLeft,
  ChevronRight,
} from "lucide-react";
import { Frame, useLab, set, send, label, fmt, vec } from "./store";
import { Toggle } from "./ui";

const colors = ["#46c7ff", "#ac89ff", "#ffb753"];
export function Network({ s }: { s: Frame }) {
  const { pick, phase, speed, flow, at } = useLab();
  const svg = useRef<SVGSVGElement>(null),
    group = useRef<SVGGElement>(null);
  const [size, resize] = useState([700, 440]);
  const [menu, show] = useState(false);
  const [opts, change] = useState({
    Weights: false,
    Biases: true,
    Activations: true,
    Gradients: false,
    "Neuron IDs": false,
    Propagation: true,
    Contributions: false,
  });
  const zoom = React.useMemo(
    () =>
      d3
        .zoom<SVGSVGElement, unknown>()
        .scaleExtent([0.3, 6])
        .on("zoom", (e) =>
          group.current?.setAttribute("transform", e.transform),
        ),
    [],
  );
  useEffect(() => {
    const el = svg.current!;
    const observer = new ResizeObserver(([e]) =>
      resize([e.contentRect.width, e.contentRect.height]),
    );
    observer.observe(el);
    d3.select(el).call(zoom).on("dblclick.zoom", null);
    return () => {
      observer.disconnect();
      d3.select(el).on(".zoom", null);
    };
  }, []);
  function adjust(k: number) {
    const sel = d3.select(svg.current!).transition().duration(230);
    if (k) sel.call(zoom.scaleBy, k);
    else sel.call(zoom.transform, d3.zoomIdentity);
  }
  useEffect(() => {
    adjust(0);
  }, [s.names.join(), s.trace.a.map((a) => a.length).join()]);
  const [w, h] = size,
    n = s.names.length,
    a = s.trace.a;
  const high = d3.max(a, (v) => v.length)!;
  const step = Math.min(94, (h - 60) / high);
  const r = Math.max(4, Math.min(30, step * 0.362, ((w - 80) / n) * 0.24));
  const margin = Math.min(w * 0.16, 115);
  const x = d3.scaleLinear([0, n], [margin, w - margin]);
  const y = (l: number, j: number) =>
    h * 0.5 +
    13 +
    (j - (a[l].length - 1) / 2) *
      Math.min(step * 1.32, (h - 60) / a[l].length, 122);
  const color = (l: number) => colors[l === 0 ? 0 : l === n ? 2 : 1];
  const grad = !!s.trace.g && (opts.Gradients || (phase >= 8 && phase <= 10));
  const back = phase >= 8 && phase <= 10;
  const active = (l: number) =>
    phase === 2
      ? l === 0
      : phase >= 5 && phase <= 8
        ? l === n
        : phase === 9
          ? l > 0 && l < n
          : (phase >= 3 && phase <= 4) || phase === 10 || phase === 11
            ? l > 0
            : false;
  const maxWeight = d3.max(s.params, (p) => d3.max(p[0].flat(), Math.abs)) || 1;
  const maxGrad =
    d3.max(s.trace.g || [], (p) => d3.max(p[0].flat(), Math.abs)) || 1;
  const moving =
    opts.Propagation &&
    ((s.running && at === null) ||
      (phase >= 3 && phase <= 5) ||
      back ||
      phase === 12 ||
      flow > 0);
  const sample = (i: number) => {
    send("select", { index: (i + s.x.length) % s.x.length });
  };
  return (
    <section className="network">
      <div className="canvasHead">
        <h2>
          <Workflow />
          Network Canvas
        </h2>
        <div className="sample">
          <button
            disabled={at !== null || phase > 1}
            title="Previous sample"
            onClick={() => sample((s.index ?? 0) - 1)}
          >
            <ChevronLeft />
          </button>
          <select
            aria-label="Training sample"
            disabled={at !== null || phase > 1}
            value={s.index ?? -1}
            onChange={(e) => sample(+e.target.value)}
          >
            {s.index === null && <option value="-1">Custom input</option>}
            {s.x.map((v, i) => (
              <option key={i} value={i}>
                Sample {i + 1} · [{s.gate ? v.join(", ") : vec(v, 2)}]
              </option>
            ))}
          </select>
          <button
            title="Next sample"
            disabled={at !== null || phase > 1}
            onClick={() => sample((s.index ?? -1) + 1)}
          >
            <ChevronRight />
          </button>
        </div>
        <button
          className="icon"
          title="Display settings"
          onClick={() => show(!menu)}
        >
          <Settings2 />
        </button>
        {menu && (
          <div className="popover">
            {Object.entries(opts).map(([k, v]) => (
              <div key={k}>
                {k}
                <Toggle
                  name={k}
                  on={v}
                  change={() => change({ ...opts, [k]: !v })}
                />
              </div>
            ))}
          </div>
        )}
      </div>
      <svg ref={svg} className="diagram">
        <style>{`@keyframes signal${n}{0%{stroke-dashoffset:.08;opacity:1}${99 / n}%{stroke-dashoffset:-1;opacity:1}${100 / n}%,100%{stroke-dashoffset:-1;opacity:0}}`}</style>
        <defs>
          {colors.map((c, i) => (
            <radialGradient key={i} id={"halo" + i}>
              <stop stopColor={c} stopOpacity=".3" />
              <stop offset="1" stopColor={c} stopOpacity="0" />
            </radialGradient>
          ))}
        </defs>
        <g ref={group}>
          {a.map((v, l) => (
            <g key={l} textAnchor="middle">
              <text
                x={x(l)}
                y={21}
                fill={color(l)}
                fontSize={w / n < 135 ? 10 : 13}
                fontWeight="600"
              >
                {!l ? "Input" : l === n ? "Output" : "Hidden " + l}
              </text>
              <text x={x(l)} y={40} fill="#8e9bb0" fontSize={11}>
                {!l
                  ? v.length + " feature" + (v.length === 1 ? "" : "s")
                  : s.names[l - 1]}
              </text>
            </g>
          ))}
          {s.params.map(([weights], k) =>
            weights.map((row, i) =>
              row.map((weight, j) => {
                const l = k + 1,
                  selected =
                    pick.i !== undefined
                      ? pick.l === l && pick.i === i && pick.j === j
                      : (pick.l === k && pick.j === i) ||
                        (pick.l === l && pick.j === j);
                const g = s.trace.g?.[k][0][i][j],
                  contrib = a[k][i] * weight;
                const mag =
                  grad && g != null
                    ? Math.abs(g) / maxGrad
                    : Math.abs(weight) / maxWeight;
                const path =
                  "M" + x(k) + "," + y(k, i) + "L" + x(l) + "," + y(l, j);
                const stroke =
                  weight > 0 ? "#30dda0" : weight < 0 ? "#ff6578" : "#758198";
                const t = 0.27 + (0.4 * ((j + i) % 3)) / 2;
                const txt =
                  high > 6 && !selected
                    ? ""
                    : [
                        opts.Weights ? fmt(weight, 3) : "",
                        grad && g != null ? "∇" + fmt(g, 3) : "",
                        opts.Contributions || phase === 3
                          ? "× " + fmt(contrib, 3)
                          : "",
                      ]
                        .filter(Boolean)
                        .join(" ");
                return (
                  <g
                    className="wire"
                    key={i + "-" + j}
                    onClick={() => set({ pick: { l, i, j } })}
                  >
                    <path
                      d={path}
                      stroke={stroke}
                      strokeWidth={0.9 + mag * 2 + (selected ? 0.65 : 0)}
                      opacity={Math.min(
                        1,
                        0.32 + mag * 0.5 + (selected ? 0.24 : 0),
                      )}
                    />
                    {moving && (
                      <path
                        key={phase + "-" + flow}
                        className="pulse"
                        d={
                          back
                            ? "M" +
                              x(l) +
                              "," +
                              y(l, j) +
                              "L" +
                              x(k) +
                              "," +
                              y(k, i)
                            : path
                        }
                        pathLength="1"
                        stroke={grad ? "#d8beff" : "#ccf7ff"}
                        strokeWidth={2.6}
                        style={
                          {
                            animationName: "signal" + n,
                            animationDuration: (n * 0.85) / speed + "s",
                            animationDelay:
                              ((back ? n - l : k) * 0.85) / speed + "s",
                            "--part": 1 / n,
                          } as React.CSSProperties
                        }
                      />
                    )}
                    <path d={path} stroke="transparent" strokeWidth="10">
                      <title>
                        {label(k, i, n)} → {label(l, j, n)} · w = {weight} · xw
                        = {contrib} {g != null ? " · ∂L/∂w = " + g : ""}
                      </title>
                    </path>
                    {txt && (
                      <text
                        className="edgeText"
                        x={x(k) * (1 - t) + x(l) * t}
                        y={y(k, i) * (1 - t) + y(l, j) * t}
                        fill={stroke}
                      >
                        {txt}
                      </text>
                    )}
                  </g>
                );
              }),
            ),
          )}
          {a.map((v, l) =>
            v.map((val, j) => {
              const selected = pick.l === l && pick.j === j && pick.i == null,
                c = color(l),
                b = l ? s.params[l - 1][1][j] : 0;
              const delta = l ? s.trace.delta?.[l - 1][j] : undefined;
              const tint = val < 0 ? "#ff7190" : c;
              return (
                <g
                  className="neuron"
                  key={l + "-" + j}
                  transform={"translate(" + x(l) + "," + y(l, j) + ")"}
                  onClick={() => set({ pick: { l, j } })}
                >
                  <title>
                    {label(l, j, n)} · a = {val}
                    {l ? " · b = " + b : ""}
                  </title>
                  <circle
                    r={r * 1.85}
                    fill={"url(#halo" + colors.indexOf(c) + ")"}
                    opacity={0.4 + Math.min(1, Math.abs(val))}
                  />
                  {(selected || active(l)) && (
                    <circle
                      r={r + 5}
                      fill="none"
                      stroke={selected ? c : "#deedff"}
                      strokeWidth="1.5"
                      opacity=".85"
                      strokeDasharray={selected ? "" : "4 3"}
                    />
                  )}
                  <circle
                    r={r}
                    fill="#0d1420"
                    stroke={c}
                    strokeWidth={selected ? 2.6 : 1.7}
                  />
                  <circle
                    r={r - 1}
                    fill={tint}
                    opacity={0.09 + Math.min(1, Math.abs(val)) * 0.27}
                  />
                  {opts.Activations && (
                    <text
                      textAnchor="middle"
                      dy=".34em"
                      fontSize={r * 0.49}
                      fill={val < 0 ? "#ffbbcd" : "#f4f7ff"}
                    >
                      {grad && delta != null
                        ? delta.toFixed(2)
                        : !l && s.gate
                          ? val
                          : Math.abs(val) < 100
                            ? val.toFixed(2)
                            : val.toPrecision(2)}
                    </text>
                  )}
                  {l > 0 && opts.Biases && s.c.bias && (
                    <g
                      transform={
                        "translate(" + r * 0.76 + ",-" + r * 0.76 + ")"
                      }
                    >
                      <circle
                        r={r * 0.31}
                        fill="#212439"
                        stroke={b === 0 ? c : b > 0 ? "#36dcaa" : "#ff6479"}
                      />
                      <text
                        textAnchor="middle"
                        dy=".34em"
                        fill={c}
                        fontSize={r * 0.36}
                      >
                        b
                      </text>
                    </g>
                  )}
                  {opts["Neuron IDs"] && (
                    <text
                      x={-r - 9}
                      textAnchor="end"
                      dy=".35em"
                      fill={c}
                      className="edgeText"
                    >
                      {label(l, j, n)}
                    </text>
                  )}
                </g>
              );
            }),
          )}
        </g>
      </svg>
      <div className="canvasFoot">
        {grad && <small>δ nodes · ∇ weights</small>}
        <span>
          <i className="positive" />
          Positive
        </span>
        <span>
          <i className="negative" />
          Negative
        </span>
        <span className="biasKey">ⓑ Bias</span>
        <div className="zoom">
          <button title="Zoom out" onClick={() => adjust(0.8)}>
            <Minus />
          </button>
          <button title="Zoom in" onClick={() => adjust(1.25)}>
            <Plus />
          </button>
          <button title="Fit to screen" onClick={() => adjust(0)}>
            <Scan />
          </button>
          <button
            title="Expand canvas"
            onClick={() => {
              if (document.fullscreenElement) document.exitFullscreen();
              else svg.current?.parentElement?.requestFullscreen();
            }}
          >
            <Maximize />
          </button>
        </div>
      </div>
    </section>
  );
}
