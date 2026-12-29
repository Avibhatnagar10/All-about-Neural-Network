import React from "react";
import katex from "katex";
import { ChevronDown } from "lucide-react";
export function MathLine({ tex }: { tex: string }) {
  return (
    <div
      className="math"
      dangerouslySetInnerHTML={{
        __html: katex.renderToString(tex, { throwOnError: false }),
      }}
    />
  );
}
export function Select({
  value,
  options,
  onChange,
  title,
}: {
  value: string;
  options: string[];
  onChange: (s: string) => void;
  title?: string;
}) {
  return (
    <div className="select">
      <select
        aria-label={title}
        value={value}
        onChange={(e) => onChange(e.target.value)}
      >
        {options.map((x) => (
          <option key={x}>{x}</option>
        ))}
      </select>
      <ChevronDown size={14} />
    </div>
  );
}
export function Num({
  value,
  onChange,
  min,
  max,
  step = 1,
  title,
}: {
  value: number;
  onChange: (x: number) => void;
  min?: number;
  max?: number;
  step?: number | string;
  title?: string;
}) {
  return (
    <input
      type="number"
      aria-label={title}
      key={value}
      defaultValue={value}
      min={min}
      max={max}
      step={step}
      onKeyDown={(e) => {
        if (e.key === "Enter") e.currentTarget.blur();
      }}
      onBlur={(e) => {
        const t = e.target;
        if (t.value && t.checkValidity() && t.valueAsNumber !== value)
          onChange(t.valueAsNumber);
        else t.value = String(value);
      }}
    />
  );
}
export function Row({
  name,
  children,
}: {
  name: string;
  children: React.ReactNode;
}) {
  return (
    <div className="row">
      <span>{name}</span>
      <div>{children}</div>
    </div>
  );
}
export function Toggle({
  on,
  change,
  name,
}: {
  on: boolean;
  change: () => void;
  name: string;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-label={name}
      aria-checked={on}
      className={"switch " + (on ? "on" : "")}
      onClick={change}
    >
      <i />
    </button>
  );
}
