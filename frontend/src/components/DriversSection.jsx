import { Bar, BarChart, CartesianGrid, Cell, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { CORAL, GRID, TEAL, TICK, TOOLTIP } from "../theme.js";
import { fmt } from "../utils.js";
import Reveal from "./Reveal.jsx";

export default function DriversSection({ results }) {
  const rows = results.feature_importance;
  const top = rows[0];
  const idle = rows.filter((r) => r.mae_increase <= 0.25).map((r) => r.label);

  return (
    <section id="drivers" className="section">
      <div className="container">
        <Reveal>
          <p className="kicker">07 · What the network relies on</p>
          <h2>Permutation importance</h2>
          <p className="section-lead">
            Shuffle one input at a time in the test set and measure how much the error grows. A big increase means the model
            depends on that input; a value near zero means it adds almost nothing.
          </p>
        </Reveal>
        <Reveal>
          <div className="panel chart-card">
            <ResponsiveContainer width="100%" height={260}>
              <BarChart data={rows} layout="vertical" margin={{ top: 4, right: 30, bottom: 4, left: 8 }}>
                <CartesianGrid horizontal={false} stroke={GRID} />
                <XAxis type="number" tick={TICK} label={{ value: "Increase in MAE when shuffled (percentage points)", position: "insideBottom", offset: -2, fill: "#a9b7cf", fontSize: 12 }} height={50} />
                <YAxis type="category" dataKey="label" width={150} tick={TICK} />
                <ReferenceLine x={0} stroke="rgba(255,255,255,0.4)" />
                <Tooltip {...TOOLTIP} formatter={(v) => `${fmt(v, 2)} pts`} cursor={{ fill: "rgba(255,255,255,0.06)" }} />
                <Bar dataKey="mae_increase" name="MAE increase" radius={[0, 4, 4, 0]}>
                  {rows.map((r) => <Cell key={r.feature} fill={r.mae_increase > 0.25 ? TEAL : CORAL} />)}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
            <p className="chart-note">
              {top.label} matters most (+{fmt(top.mae_increase, 1)} pts when shuffled).
              {idle.length > 0 && ` ${idle.join(" and ")} add${idle.length === 1 ? "s" : ""} almost nothing here.`}
              {" "}This describes what the model uses, not what causes internet adoption.
            </p>
          </div>
        </Reveal>
      </div>
    </section>
  );
}
