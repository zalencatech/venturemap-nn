import { fmt } from "../utils.js";
import Reveal from "./Reveal.jsx";

const KIND_LABEL = {
  baseline: "Baseline",
  reference: "Project 2 model",
  "optuna-study": "Optuna study (parent of the trials)",
  "final-model": "Final neural network",
};

export default function MlflowSection({ results }) {
  const m = results.mlflow;
  const reload = results.checklist.final_model_logged.reload;
  const trials = m.runs_by_kind["optuna-trial"] ?? 0;

  return (
    <section id="mlflow" className="section">
      <div className="container">
        <Reveal>
          <p className="kicker">05 · Experiment tracking</p>
          <h2>{m.runs_total} runs, one place to compare them</h2>
          <p className="section-lead">
            MLflow records each run's settings, scores, loss curves and, for the final run, the model itself. The runs below are
            read back from MLflow's own database. The live interface runs on the laptop; this page is a snapshot of what it shows.
          </p>
        </Reveal>

        <div className="grid-2">
          <Reveal>
            <div className="panel chart-card">
              <h3>Runs in "{m.experiment}"</h3>
              <div className="table-wrap">
                <table className="compact">
                  <thead><tr><th>Run</th><th>What it is</th><th className="num">CV MAE</th><th className="num">Test MAE</th></tr></thead>
                  <tbody>
                    {m.key_runs.map((run) => (
                      <tr key={run.name}>
                        <td>{run.name}</td>
                        <td className="wrap">{KIND_LABEL[run.kind] ?? run.kind}</td>
                        <td className="num">{run.best_cv_mae == null ? "—" : fmt(run.best_cv_mae, 2)}</td>
                        <td className="num">{run.test_mae == null ? "—" : fmt(run.test_mae, 2)}</td>
                      </tr>
                    ))}
                    <tr><td>trial-00 … trial-{String(trials - 1).padStart(2, "0")}</td><td className="wrap">{trials} nested runs under the Optuna study</td><td className="num">see Optuna section</td><td className="num">—</td></tr>
                  </tbody>
                </table>
              </div>
              <p className="chart-note">Test MAE is filled in only for runs that were scored on the test countries. Trials are never scored on them.</p>
            </div>
          </Reveal>

          <Reveal delay={100}>
            <div className="panel chart-card">
              <h3>Registered model</h3>
              <table className="compact">
                <tbody>
                  <tr><td>Name</td><td className="num">{m.registered_model.name}</td></tr>
                  <tr><td>Version</td><td className="num">{m.registered_model.version}</td></tr>
                  <tr><td>Alias</td><td className="num">{m.registered_model.alias}</td></tr>
                  <tr><td>Reload check</td><td className="num">{reload.identical_predictions ? "identical predictions" : "predictions differ"} ({reload.rows_compared} rows)</td></tr>
                </tbody>
              </table>
              <h3 style={{ marginTop: 16 }}>Open the MLflow interface</h3>
              <pre>{`python main.py
mlflow ui --backend-store-uri sqlite:///mlflow.db`}</pre>
              <p className="chart-note">
                Then visit <code>http://127.0.0.1:5000</code>. Under <em>Experiments</em> tick several runs and press <em>Compare</em>;
                under <em>Models</em> the registered model is listed with its version.
              </p>
            </div>
          </Reveal>
        </div>
      </div>
    </section>
  );
}
