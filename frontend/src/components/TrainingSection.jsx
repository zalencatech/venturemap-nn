import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { GOLD, GRID, LEGEND_STYLE, TEAL, TICK, TOOLTIP } from "../theme.js";
import { argmin, fmt } from "../utils.js";
import Reveal from "./Reveal.jsx";

export default function TrainingSection({ results }) {
  const best = results.curves.best_trial_fold1;
  const final = results.curves.final_model.train_loss;

  const cvData = best.train_loss.map((loss, i) => ({ epoch: i + 1, train_loss: loss, val_mae: best.val_mae[i] }));
  const finalData = final.map((loss, i) => ({ epoch: i + 1, train_loss: loss }));
  const lowest = argmin(best.val_mae);
  const endVal = best.val_mae[best.val_mae.length - 1];

  return (
    <section id="training" className="section">
      <div className="container">
        <Reveal>
          <p className="kicker">04 · Training</p>
          <h2>Watching the network learn</h2>
          <p className="section-lead">
            These are the curves MLflow stores for every run. The loss is the average squared (or Huber) error on the standardised
            target, so only its direction matters; the validation error is in percentage points of internet use.
          </p>
        </Reveal>

        <div className="grid-2">
          <Reveal>
            <div className="panel chart-card">
              <h3>Best trial, first cross-validation fold</h3>
              <p className="chart-sub">Training loss (left) and error on the fold's unseen countries (right)</p>
              <ResponsiveContainer width="100%" height={300}>
                <LineChart data={cvData} margin={{ top: 8, right: 8, bottom: 26, left: 0 }}>
                  <CartesianGrid stroke={GRID} />
                  <XAxis dataKey="epoch" tick={TICK} label={{ value: "Epoch", position: "insideBottom", offset: -14, fill: "#a9b7cf", fontSize: 12 }} />
                  <YAxis yAxisId="loss" tick={TICK} width={44} />
                  <YAxis yAxisId="mae" orientation="right" tick={TICK} width={40} />
                  <Tooltip {...TOOLTIP} formatter={(v, name) => (name === "Validation MAE (pts)" ? `${fmt(v, 2)} pts` : fmt(v, 4))} labelFormatter={(l) => `Epoch ${l}`} />
                  <Legend wrapperStyle={LEGEND_STYLE} verticalAlign="top" height={28} />
                  <Line yAxisId="loss" type="monotone" dataKey="train_loss" name="Training loss" stroke={TEAL} strokeWidth={2} dot={false} isAnimationActive={false} />
                  <Line yAxisId="mae" type="monotone" dataKey="val_mae" name="Validation MAE (pts)" stroke={GOLD} strokeWidth={2} dot={false} isAnimationActive={false} />
                </LineChart>
              </ResponsiveContainer>
              <p className="chart-note">
                On this fold the validation error was lowest at epoch {lowest + 1} ({fmt(best.val_mae[lowest], 2)} pts) and ended at {fmt(endVal, 2)} pts.
                {endVal - best.val_mae[lowest] > 1 ? " It rose again towards the end, a sign of starting to overfit." : " It stayed close to its lowest value, so there is no strong sign of overfitting on this fold."}
              </p>
            </div>
          </Reveal>

          <Reveal delay={100}>
            <div className="panel chart-card">
              <h3>Final model, all training countries</h3>
              <p className="chart-sub">Training loss only: the test countries are not looked at while training</p>
              <ResponsiveContainer width="100%" height={300}>
                <LineChart data={finalData} margin={{ top: 8, right: 16, bottom: 26, left: 0 }}>
                  <CartesianGrid stroke={GRID} />
                  <XAxis dataKey="epoch" tick={TICK} label={{ value: "Epoch", position: "insideBottom", offset: -14, fill: "#a9b7cf", fontSize: 12 }} />
                  <YAxis tick={TICK} width={44} />
                  <Tooltip {...TOOLTIP} formatter={(v) => fmt(v, 4)} labelFormatter={(l) => `Epoch ${l}`} />
                  <Line type="monotone" dataKey="train_loss" name="Training loss" stroke={TEAL} strokeWidth={2} dot={false} isAnimationActive={false} />
                </LineChart>
              </ResponsiveContainer>
              <p className="chart-note">Loss fell from {fmt(final[0], 3)} in the first epoch to {fmt(final[final.length - 1], 3)} in the last of {final.length} epochs.</p>
            </div>
          </Reveal>
        </div>
      </div>
    </section>
  );
}
