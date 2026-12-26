import { GITHUB_REPO_URL } from "../config.js";
import { fmt } from "../utils.js";
import Reveal from "./Reveal.jsx";

// The five items of the assignment. Where the results file can show evidence, it is shown;
// two items (own laptop, own commits) are confirmed by the evaluator in person.
export default function Checklist({ results }) {
  const c = results.checklist;
  const reload = c.final_model_logged.reload;

  const items = [
    {
      title: "Runs on the student's own laptop",
      ok: c.own_laptop.run_seconds > 0,
      lines: [
        `Plain CPU, no GPU needed (Python ${c.own_laptop.python})`,
        `The whole project ran in ${fmt(c.own_laptop.run_seconds, 0)} seconds`,
        `Command: ${c.own_laptop.command}`,
      ],
    },
    {
      title: "Student's own commits on GitHub",
      info: true,
      lines: [
        "Each of the four members committed their own files",
        "The history shows who wrote what",
      ],
      link: [`${GITHUB_REPO_URL}/commits`, "Open the commit history ↗"],
    },
    {
      title: "PyTorch model trains",
      ok: c.pytorch_trains.last_epoch_loss < c.pytorch_trains.first_epoch_loss,
      lines: [
        `${c.pytorch_trains.parameters} trainable parameters, ${c.pytorch_trains.optimizer}, ${c.pytorch_trains.epochs} epochs`,
        `Training loss fell from ${c.pytorch_trains.first_epoch_loss} to ${c.pytorch_trains.last_epoch_loss}`,
      ],
    },
    {
      title: "Runs visible in the MLflow UI",
      ok: c.mlflow_runs.runs_total > 0,
      lines: [
        `${c.mlflow_runs.runs_total} runs in the experiment "${c.mlflow_runs.experiment}"`,
        `${c.mlflow_runs.trial_runs} Optuna trials, each with its settings, scores and loss curves`,
        `Open: ${c.mlflow_runs.ui_command}`,
      ],
    },
    {
      title: "Final model logged in MLflow",
      ok: reload.identical_predictions,
      lines: [
        `Registered as "${c.final_model_logged.registered_name}", version ${c.final_model_logged.version}, alias "${c.final_model_logged.alias}"`,
        `Loaded back from MLflow and compared on ${reload.rows_compared} rows`,
        reload.identical_predictions
          ? `Identical predictions (largest difference ${reload.max_abs_difference})`
          : `Predictions differ (largest difference ${reload.max_abs_difference})`,
      ],
    },
  ];

  return (
    <section id="checklist" className="section">
      <div className="container">
        <Reveal>
          <p className="kicker">01 · Requirements</p>
          <h2>The checklist, with evidence</h2>
          <p className="section-lead">
            Ticks come from the saved results file, which the code writes while the project runs. The evaluator confirms the laptop
            and commit items in person.
          </p>
        </Reveal>
        <div className="grid-2">
          {items.map((item, i) => (
            <Reveal key={item.title} delay={i * 80}>
              <div className="panel check-card">
                <div className="check-head">
                  <span className={`tick${item.info ? " info" : item.ok ? " ok" : " bad"}`}
                        aria-label={item.info ? "see link" : item.ok ? "done" : "failed"}>{item.info ? "→" : item.ok ? "✓" : "✕"}</span>
                  <h3>{item.title}</h3>
                </div>
                <ul>{item.lines.map((line) => <li key={line}>{line}</li>)}</ul>
                {item.link && <p className="chart-note"><a href={item.link[0]} target="_blank" rel="noreferrer">{item.link[1]}</a></p>}
              </div>
            </Reveal>
          ))}
        </div>
      </div>
    </section>
  );
}
