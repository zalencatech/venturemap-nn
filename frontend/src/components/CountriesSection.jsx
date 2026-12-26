import { useMemo, useState } from "react";
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { GOLD, GRID, LEGEND_STYLE, TEAL, TICK, TOOLTIP } from "../theme.js";
import { fmt, groupBy } from "../utils.js";
import Counter from "./Counter.jsx";
import Reveal from "./Reveal.jsx";

export default function CountriesSection({ results }) {
  const loco = results.leave_one_country_out;
  const byCountry = useMemo(() => groupBy(loco.predictions, (r) => r.country_name), [loco]);
  const stats = useMemo(() => [...byCountry.entries()].map(([name, rows]) => ({
    name,
    mae: rows.reduce((s, r) => s + Math.abs(r.predicted - r.actual), 0) / rows.length,
    isTest: results.split.test_countries.includes(name),
  })).sort((a, b) => a.mae - b.mae), [byCountry, results]);

  const names = stats.map((s) => s.name).sort((a, b) => a.localeCompare(b));
  const [selected, setSelected] = useState(stats[stats.length - 1].name);   // starts on the hardest country
  const rows = byCountry.get(selected) ?? [];
  const current = stats.find((s) => s.name === selected);

  return (
    <section id="countries" className="section">
      <div className="container">
        <Reveal>
          <p className="kicker">08 · Robustness check</p>
          <h2>Every country, predicted without ever seeing it</h2>
          <p className="section-lead">
            The test above uses only a few countries. As a steadier check, each of the {byCountry.size} countries is predicted by a
            network trained on the other {byCountry.size - 1} (leave-one-country-out), using the settings Optuna already chose.
          </p>
        </Reveal>

        <div className="grid-3">
          <Reveal><div className="panel metric"><div className="stat-label">MAE</div><div className="stat-value"><Counter value={loco.metrics.mae} /> pts</div><div className="stat-note">all {loco.predictions.length} country-years</div></div></Reveal>
          <Reveal delay={80}><div className="panel metric"><div className="stat-label">RMSE</div><div className="stat-value"><Counter value={loco.metrics.rmse} /> pts</div><div className="stat-note">penalises big misses</div></div></Reveal>
          <Reveal delay={160}><div className="panel metric"><div className="stat-label">R²</div><div className="stat-value"><Counter value={loco.metrics.r2} digits={2} /></div><div className="stat-note">1 is perfect</div></div></Reveal>
        </div>

        <Reveal>
          <div className="panel chart-card">
            <div className="chart-head">
              <h3>{selected}</h3>
              <label className="field inline">
                <span>Country</span>
                <select value={selected} onChange={(e) => setSelected(e.target.value)}>
                  {names.map((n) => <option key={n} value={n}>{n}</option>)}
                </select>
              </label>
            </div>
            <p className="chart-sub">
              Mean error {fmt(current.mae, 1)} pts · {current.isTest ? "one of the held-out test countries" : "a training country in the main experiment"}
            </p>
            <ResponsiveContainer width="100%" height={300}>
              <LineChart data={rows} margin={{ top: 8, right: 16, bottom: 4, left: 0 }}>
                <CartesianGrid stroke={GRID} />
                <XAxis dataKey="year" tick={TICK} />
                <YAxis domain={[0, 100]} tick={TICK} width={40} unit="%" />
                <Tooltip {...TOOLTIP} formatter={(v) => `${fmt(v, 1)}%`} />
                <Legend wrapperStyle={LEGEND_STYLE} />
                <Line type="monotone" dataKey="actual" name="Actual" stroke={TEAL} strokeWidth={2.5} dot={{ r: 3 }} />
                <Line type="monotone" dataKey="predicted" name="Predicted" stroke={GOLD} strokeWidth={2.5} strokeDasharray="6 4" dot={{ r: 3 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Reveal>

        <Reveal>
          <div className="panel pad">
            <h3>Error by country</h3>
            <div className="bars">
              {stats.map((s) => (
                <button key={s.name} type="button" className={`bar-row${s.name === selected ? " on" : ""}`} onClick={() => setSelected(s.name)}>
                  <span className="bar-label">{s.name}</span>
                  <span className="bar-track"><span className="bar-fill" style={{ width: `${(s.mae / stats[stats.length - 1].mae) * 100}%` }} /></span>
                  <span className="bar-value">{fmt(s.mae, 1)} pts</span>
                </button>
              ))}
            </div>
          </div>
        </Reveal>
      </div>
    </section>
  );
}
