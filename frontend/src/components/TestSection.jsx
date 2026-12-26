import { CartesianGrid, Legend, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, Bar, BarChart, Cell } from "recharts";
import { CORAL, GRID, LEGEND_STYLE, PALETTE, TEAL, TICK, TOOLTIP } from "../theme.js";
import { fmt, groupBy } from "../utils.js";
import Counter from "./Counter.jsx";
import Reveal from "./Reveal.jsx";

function Metric({ label, value, base, unit = "", digits = 1, good }) {
  return (
    <div className="panel metric">
      <div className="stat-label">{label}</div>
      <div className="stat-value"><Counter value={value} digits={digits} />{unit}</div>
      <div className="stat-note">baseline: {fmt(base, digits)}{unit} · {good}</div>
    </div>
  );
}

export default function TestSection({ results }) {
  const final = results.final_model;
  const t = final.test;
  const b = final.baseline_test;
  const byCountry = groupBy(results.test_predictions, (r) => r.country_name);
  const s = final.seed_spread;
  const worst = results.test_errors_by_country[0];
  const best = results.test_errors_by_country[results.test_errors_by_country.length - 1];

  return (
    <section id="test" className="section">
      <div className="container">
        <Reveal>
          <p className="kicker">06 · Held-out test</p>
          <h2>Scored once, on countries it never saw</h2>
          <p className="section-lead">
            After tuning, the final network was scored a single time on {results.split.test_countries.length} held-out
            countries ({results.split.test_countries.join(", ")}). The baseline always predicts the training average.
          </p>
        </Reveal>

        <div className="grid-3">
          <Reveal><Metric label="MAE" value={t.mae} base={b.mae} unit=" pts" good="lower is better" /></Reveal>
          <Reveal delay={80}><Metric label="RMSE" value={t.rmse} base={b.rmse} unit=" pts" good="lower is better" /></Reveal>
          <Reveal delay={160}><Metric label="R²" value={t.r2} base={b.r2} digits={2} good="1 is perfect, 0 = average" /></Reveal>
        </div>

        <Reveal>
          <div className="panel chart-card compare-card">
            <h3>Network vs our earlier model</h3>
            <p className="chart-sub">Test error (MAE) on the same {results.split.test_countries.length} countries, same split</p>
            <ResponsiveContainer width="100%" height={190}>
              <BarChart data={results.comparison} layout="vertical" margin={{ top: 4, right: 30, bottom: 4, left: 8 }}>
                <CartesianGrid horizontal={false} stroke={GRID} />
                <XAxis type="number" tick={TICK} />
                <YAxis type="category" dataKey="name" width={190} tick={TICK} />
                <Tooltip {...TOOLTIP} formatter={(v) => `${fmt(v, 2)} pts`} cursor={{ fill: "rgba(255,255,255,0.06)" }} />
                <Bar dataKey="mae" name="Test MAE" radius={[0, 4, 4, 0]}>
                  {results.comparison.map((d) => <Cell key={d.name} fill={d.kind === "final" ? TEAL : d.kind === "reference" ? PALETTE[4] : "#6b7a93"} />)}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
            <p className="chart-note">
              The gradient boosting model from Project 2 was fitted again here with its tuned settings so both models see exactly the same countries.
              Retraining the network with {s.seeds.length} other random seeds gave a test MAE of {fmt(s.mean, 1)} ± {fmt(s.std, 1)} (range {fmt(s.min, 1)} to {fmt(s.max, 1)}),
              so the result does not hinge on one lucky start. With only {results.split.test_countries.length} test countries the gap between the two
              models should still be read as indicative, not as proof that one method is better.
            </p>
          </div>
        </Reveal>

        <div className="grid-2">
          <Reveal>
            <div className="panel chart-card">
              <h3>Predicted vs actual internet use</h3>
              <p className="chart-sub">Each dot is one country-year of the test set. Dots on the diagonal are perfect predictions.</p>
              <ResponsiveContainer width="100%" height={340}>
                <ScatterChart margin={{ top: 8, right: 16, bottom: 28, left: 0 }}>
                  <CartesianGrid stroke={GRID} />
                  <XAxis type="number" dataKey="actual" domain={[0, 100]} tick={TICK} name="Actual" unit="%"
                         label={{ value: "Actual internet users (%)", position: "insideBottom", offset: -14, fill: "#a9b7cf", fontSize: 12 }} />
                  <YAxis type="number" dataKey="predicted" domain={[0, 100]} tick={TICK} name="Predicted" unit="%" width={44}
                         label={{ value: "Predicted (%)", angle: -90, position: "insideLeft", fill: "#a9b7cf", fontSize: 12 }} />
                  <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 100, y: 100 }]} stroke="rgba(255,255,255,0.4)" strokeDasharray="5 5" />
                  <Tooltip {...TOOLTIP} cursor={{ strokeDasharray: "3 3" }} />
                  <Legend wrapperStyle={LEGEND_STYLE} />
                  {[...byCountry.entries()].map(([name, rows], i) => (
                    <Scatter key={name} name={name} data={rows} fill={PALETTE[i % PALETTE.length]} fillOpacity={0.85} />
                  ))}
                </ScatterChart>
              </ResponsiveContainer>
            </div>
          </Reveal>

          <Reveal delay={100}>
            <div className="panel chart-card">
              <h3>Error by test country</h3>
              <p className="chart-sub">Mean absolute error in percentage points</p>
              <ResponsiveContainer width="100%" height={260}>
                <BarChart data={results.test_errors_by_country} layout="vertical" margin={{ top: 4, right: 24, bottom: 4, left: 8 }}>
                  <CartesianGrid horizontal={false} stroke={GRID} />
                  <XAxis type="number" tick={TICK} />
                  <YAxis type="category" dataKey="country" width={130} tick={TICK} />
                  <Tooltip {...TOOLTIP} formatter={(v) => `${fmt(v, 1)} pts`} cursor={{ fill: "rgba(255,255,255,0.06)" }} />
                  <Bar dataKey="mae" name="MAE" radius={[0, 4, 4, 0]}>
                    {results.test_errors_by_country.map((d) => <Cell key={d.country} fill={d.mae > t.mae ? CORAL : TEAL} />)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
              <p className="chart-note">
                Hardest: {worst.country} ({fmt(worst.mae, 1)} pts). Easiest: {best.country} ({fmt(best.mae, 1)} pts).
                With only {results.split.test_countries.length} test countries, one hard case moves the overall score a lot; the
                all-country check below is steadier.
              </p>
            </div>
          </Reveal>
        </div>
      </div>
    </section>
  );
}
