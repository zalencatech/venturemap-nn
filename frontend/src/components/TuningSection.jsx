import { Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { GOLD, GRID, LEGEND_STYLE, PALETTE, TEAL, TICK, TOOLTIP } from "../theme.js";
import { SETTING_LABEL, fmt, settingsText } from "../utils.js";
import Reveal from "./Reveal.jsx";

export default function TuningSection({ results }) {
  const trials = results.trials;
  const t = results.checklist.tuning;
  const top = [...trials].sort((a, b) => a.cv_mae - b.cv_mae).slice(0, 8);
  const importance = results.param_importance.map((r) => ({ ...r, label: SETTING_LABEL[r.param] ?? r.param }));
  const first = trials[0].cv_mae;
  const worst = Math.max(...trials.map((r) => r.cv_mae));

  return (
    <section id="tuning" className="section">
      <div className="container">
        <Reveal>
          <p className="kicker">03 · Hyperparameter tuning</p>
          <h2>Optuna: {t.trials} trials, {t.trials * t.folds} trainings</h2>
          <p className="section-lead">
            Each trial is one set of network settings, scored with {t.folds}-fold cross-validation inside the training countries
            ({t.cv}). Optuna uses the scores of earlier trials to pick better settings for later ones, so it needs far fewer tries
            than a full grid. The test countries are never used here.
          </p>
        </Reveal>

        <div className="grid-2">
          <Reveal>
            <div className="panel chart-card">
              <h3>Every trial, and the best score so far</h3>
              <p className="chart-sub">Cross-validated MAE in percentage points (lower is better)</p>
              <ResponsiveContainer width="100%" height={300}>
                <LineChart data={trials} margin={{ top: 8, right: 16, bottom: 26, left: 0 }}>
                  <CartesianGrid stroke={GRID} />
                  <XAxis dataKey="trial" tick={TICK} label={{ value: "Trial number", position: "insideBottom", offset: -14, fill: "#a9b7cf", fontSize: 12 }} />
                  <YAxis tick={TICK} width={40} domain={[0, (max) => Math.ceil(max + 1)]} allowDecimals={false} />
                  <Tooltip {...TOOLTIP} formatter={(v) => `${fmt(v, 2)} pts`} labelFormatter={(l) => `Trial ${l}`} />
                  <Legend wrapperStyle={LEGEND_STYLE} verticalAlign="top" height={28} />
                  <Line type="monotone" dataKey="cv_mae" name="Trial score" stroke="none" dot={{ r: 4, fill: PALETTE[4], fillOpacity: 0.8 }} activeDot={{ r: 6 }} isAnimationActive={false} />
                  <Line type="stepAfter" dataKey="best_so_far" name="Best so far" stroke={TEAL} strokeWidth={2.5} dot={false} />
                </LineChart>
              </ResponsiveContainer>
              <p className="chart-note">
                The best trial (number {t.best_trial}) reached {fmt(t.best_cv_mae, 2)} pts; the first trial scored {fmt(first, 2)} and the weakest {fmt(worst, 2)}.
              </p>
            </div>
          </Reveal>

          <Reveal delay={100}>
            <div className="panel chart-card">
              <h3>Which settings mattered</h3>
              <p className="chart-sub">Optuna's fANOVA estimate: share of the score differences explained by each setting</p>
              <ResponsiveContainer width="100%" height={300}>
                <BarChart data={importance} layout="vertical" margin={{ top: 4, right: 24, bottom: 4, left: 8 }}>
                  <CartesianGrid horizontal={false} stroke={GRID} />
                  <XAxis type="number" tick={TICK} domain={[0, 1]} tickFormatter={(v) => `${Math.round(v * 100)}%`} />
                  <YAxis type="category" dataKey="label" width={120} tick={TICK} />
                  <Tooltip {...TOOLTIP} formatter={(v) => `${Math.round(v * 100)} %`} cursor={{ fill: "rgba(255,255,255,0.06)" }} />
                  <Bar dataKey="importance" name="Importance" radius={[0, 4, 4, 0]}>
                    {importance.map((d, i) => <Cell key={d.param} fill={i === 0 ? GOLD : TEAL} fillOpacity={i === 0 ? 1 : 0.75} />)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
              <p className="chart-note">With only {t.trials} trials this is a rough guide, not a precise ranking.</p>
            </div>
          </Reveal>
        </div>

        <Reveal>
          <div className="panel chart-card" style={{ marginTop: 18 }}>
            <h3>Eight best trials</h3>
            <div className="table-wrap">
              <table className="compact">
                <thead><tr><th>Trial</th><th>Settings</th><th className="num">CV MAE (± spread over folds)</th><th className="num">CV R²</th></tr></thead>
                <tbody>
                  {top.map((row) => (
                    <tr key={row.trial}>
                      <td>{row.trial}</td>
                      <td className="wrap">{settingsText(row.params)}</td>
                      <td className="num">{fmt(row.cv_mae, 2)} ± {fmt(row.cv_mae_std, 2)}</td>
                      <td className="num">{fmt(row.cv_r2, 2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </Reveal>
      </div>
    </section>
  );
}
