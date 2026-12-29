import { create } from "zustand";
export type Config = {
  dataset: string;
  layers: { n: number; fn: string }[];
  seed: number;
  init: string;
  bias: boolean;
  loss: string;
  rate: number;
  epochs: number;
  batch: number;
  optimizer: string;
  shuffle: boolean;
  samples: number;
  noise: number;
  validation: number;
  points: number[][];
  inputs: number;
};
export type Pair = [number[][], number[]];
export type Selection = { l: number; j: number; i?: number };
export type Metrics = {
  loss: number;
  acc?: number;
  mae?: number;
  mse?: number;
  matrix?: number[][];
  precision?: number;
  recall?: number;
  f1?: number;
};
export type Frame = {
  version: number;
  reason: string;
  c: Config;
  names: string[];
  params: Pair[];
  last: null | {
    old: Pair[];
    g: Pair[];
    moments: [number[][][], number[][]][];
    count: number;
    ids: number[];
    rate: number;
    method: string;
    t: number;
  };
  running: boolean;
  epoch: number;
  cursor: number;
  duration: number;
  x: number[][];
  y: number[][];
  mean: number[];
  std: number[];
  gate: boolean;
  index: number | null;
  raw: number[];
  target: number[] | null;
  trace: {
    a: number[][];
    z: number[][];
    d: number[][];
    delta?: number[][];
    g?: Pair[];
    loss?: number;
  };
  train: Metrics & { pred: number[][]; silent: boolean[][] };
  val: Metrics | null;
  test: Metrics | null;
  grid: number[] | null;
  bounds: number[][];
};
export const datasets = [
  "XOR",
  "AND",
  "OR",
  "NAND",
  "Linear regression",
  "Two Moons",
  "Circles",
  "Spiral",
  "Clusters",
];
export const functions = ["Tanh", "Sigmoid", "ReLU", "Leaky ReLU", "Linear"];
export const fmt = (n?: number | null, d = 4) =>
  n == null
    ? "—"
    : Math.abs(n) >= 10000 || (n !== 0 && Math.abs(n) < 10 ** -d)
      ? n.toExponential(2)
      : n.toFixed(d);
export const vec = (a: number[], d = 3) => a.map((x) => fmt(x, d)).join(", ");
export const label = (l: number, j: number, n: number) =>
  (l === 0 ? "X" : l === n ? "Y" : "H" + l + "-N") + (j + 1);
export const cls = (a: number[]) =>
  a.length === 1 ? Number(a[0] >= 0.5) : a.indexOf(Math.max(...a));
export const get = (p: Pair[], { l, j, i }: Selection) =>
  i === undefined ? p[l - 1][1][j] : p[l - 1][0][i][j];
export const valueName = (s: Frame, p: Selection) =>
  (p.i === undefined ? "b · " : label(p.l - 1, p.i, s.names.length) + " → ") +
  label(p.l, p.j, s.names.length);
export function parameters(s: Frame) {
  const out: Selection[] = [];
  s.params.forEach(([w, b], k) =>
    b.forEach((_, j) => {
      if (s.c.bias) out.push({ l: k + 1, j });
      w.forEach((_, i) => out.push({ l: k + 1, j, i }));
    }),
  );
  return out;
}
type State = {
  live?: Frame;
  history: Frame[];
  at: number | null;
  pick: Selection;
  tab: string;
  modal: string;
  learn: boolean;
  phase: number;
  before?: Frame;
  speed: number;
  notice: string;
  offline: boolean;
  experiment: number;
  flow: number;
};
export const useLab = create<State>(() => ({
  history: [],
  at: null,
  pick: { l: 1, j: 2 },
  tab: "Overview",
  modal: "",
  learn: false,
  phase: 0,
  speed: 1,
  notice: "",
  offline: false,
  experiment: -1,
  flow: 0,
}));
export const set = useLab.setState;
let timer: number;
export function notify(notice: string) {
  set({ notice });
  clearTimeout(timer);
  timer = window.setTimeout(() => set({ notice: "" }), 4300);
}
const socket = new WebSocket(
  (location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws",
);
socket.onclose = () => set({ offline: true });
socket.onmessage = (e) => {
  const f = JSON.parse(e.data);
  if (f.error) {
    set({ before: undefined });
    return notify(f.error);
  }
  const s: Frame = f;
  const { history, phase } = useLab.getState();
  if (["predict", "batch", "one"].includes(s.reason)) {
    const flow = s.version;
    set({ flow });
    window.setTimeout(
      () => {
        if (useLab.getState().flow === flow) set({ flow: 0 });
      },
      (s.names.length * 850) / useLab.getState().speed,
    );
  }
  const fresh = ["init", "reset", "weights", "import"].includes(s.reason);
  const record =
    fresh ||
    ["tick", "batch", "one", "edit", "pause", "cancel"].includes(s.reason);
  const h = fresh ? [s] : record ? [...history, s] : history;
  // Pin initialization and retain a bounded, read-only rolling window.
  if (h.length > 201) h.splice(1, h.length - 201);
  set({
    live: s,
    history: h,
    ...(fresh
      ? {
          pick: { l: 1, j: Math.min(2, s.params[0][1].length - 1) },
          at: null,
          flow: 0,
          phase: 0,
          before: undefined,
        }
      : s.reason === "one" && phase === 10
        ? { phase: 11 }
        : {}),
  });
};
export function send(op: string, extra: object = {}) {
  if (useLab.getState().at !== null)
    return notify("Return to live mode to make changes.");
  if (socket.readyState === 1) socket.send(JSON.stringify({ op, ...extra }));
}
export function config(patch: Partial<Config>, reset = false) {
  const c = useLab.getState().live!.c;
  send(reset ? "reset" : "configure", { config: { ...c, ...patch } });
  if (reset)
    notify("Network reinitialized · Previous parameters and history cleared");
}
export function dataset(dataset: string): Partial<Config> {
  return {
    dataset,
    points: [],
    loss:
      dataset === "Linear regression"
        ? "MSE"
        : dataset === "Clusters"
          ? "CCE"
          : "BCE",
  };
}
