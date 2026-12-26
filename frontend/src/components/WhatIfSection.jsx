import { useState } from "react";
import { CartesianGrid, Line, LineChart, ReferenceDot, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { GOLD, GRID, TEAL, TICK, TOOLTIP } from "../theme.js";
import { fmt, money } from "../utils.js";
import Reveal from "./Reveal.jsx";

const LABELS = {
  gdp_per_capita_usd: ["GDP per capita", money],
  year: ["Year", (v) => String(v)],
  gdp_growth_pct: ["GDP growth", (v) => `${v}%`],
  inflation_pct: ["Inflation", (v) => `${v}%`],
};

export default function WhatIfSection({ results }) {
  const { order, grids, predictions } = results.whatif;
  const sizes = order.map((name) => grids[name].length);

  // start in the middle of every slider
  const [index, setIndex] = useState(() => Object.fromEntries(order.map((name) => [name, Math.floor(grids[name].length / 2)])));

  // position in the flat prediction list (same nesting order as in the Python code)
  const flat = (idx) => order.reduce((acc, name, i) => acc * sizes[i] + idx[name], 0);
  const raw = predictions[flat(index)];
  const shown = Math.min(100, Math.max(0, raw));

  const curve = grids.gdp_per_capita_usd.map((gdp, i) => ({ gdp, predicted: Math.min(100, Math.max(0, predictions[flat({ ...index, gdp_per_capita_usd: i })])) }));
  const currentGdp = grids.gdp_per_capita_usd[index.gdp_per_capita_usd];

  return (
    <section id="whatif" className="section">
      <div className="container">
        <Reveal>
          <p className="kicker">09 · What-if explorer</p>
          <h2>Move the sliders, read the model</h2>
          <p className="section-lead">
            The sliders snap to a grid of inputs. For each grid point the saved model's own prediction was stored when the project ran,
            so every number here is real model output, not an estimate made in the browser.
          </p>
        </Reveal>

        <div className="grid-2">
          <Reveal>
            <div className="panel pad whatif-controls">
              {order.map((name) => {
                const [label, format] = LABELS[name];
                return (
                  <label key={name} className="slider">
                    <span className="slider-top"><span>{label}</span><strong>{format(grids[name][index[name]])}</strong></span>
                    <input type="range" min={0} max={grids[name].length - 1} value={index[name]}
                           onChange={(e) => setIndex({ ...index, [name]: Number(e.target.value) })} />
                  </label>
                );
              })}
              <div className="gauge" aria-live="polite">
                <div className="gauge-label">Predicted internet users</div>
                <div className="gauge-value">{fmt(shown, 1)}%</div>
                <div className="gauge-track"><div className="gauge-fill" style={{ width: `${shown}%` }} /></div>
                {raw !== shown && <p className="chart-note">The model output {fmt(raw, 1)}; a share of people cannot go beyond 0–100 %, so it is capped for display.</p>}
              </div>
            </div>
          </Reveal>

          <Reveal delay={100}>
            <div className="panel chart-card">
              <h3>Prediction along GDP per capita</h3>
              <p className="chart-sub">Other sliders held where you set them (year {grids.year[index.year]}, growth {grids.gdp_growth_pct[index.gdp_growth_pct]}%, inflation {grids.inflation_pct[index.inflation_pct]}%)</p>
              <ResponsiveContainer width="100%" height={320}>
                <LineChart data={curve} margin={{ top: 10, right: 16, bottom: 20, left: 0 }}>
                  <CartesianGrid stroke={GRID} />
                  <XAxis type="number" dataKey="gdp" scale="log" domain={["dataMin", "dataMax"]} tick={TICK}
                         tickFormatter={(v) => "$" + Math.round(v / 1000) + "k"}
                         label={{ value: "GDP per capita (log scale)", position: "insideBottom", offset: -12, fill: "#a9b7cf", fontSize: 12 }} />
                  <YAxis domain={[0, 100]} tick={TICK} width={40} unit="%" />
                  <Tooltip {...TOOLTIP} formatter={(v) => `${fmt(v, 1)}%`} labelFormatter={(v) => money(v)} />
                  <Line type="stepAfter" dataKey="predicted" name="Predicted" stroke={TEAL} strokeWidth={2.5} dot={false} />
                  <ReferenceDot x={currentGdp} y={shown} r={7} fill={GOLD} stroke="#fff" />
                </LineChart>
              </ResponsiveContainer>
              <p className="chart-note">A small ReLU network draws a curve made of straight pieces; it is not a law of economics.</p>
            </div>
          </Reveal>
        </div>
      </div>
    </section>
  );
}
