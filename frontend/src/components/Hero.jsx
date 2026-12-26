import Counter from "./Counter.jsx";

const NODES = [
  ["Dataset", "World Bank indicators"],
  ["Split", "by country"],
  ["PyTorch", "small neural network"],
  ["Optuna", "smart tuning"],
  ["MLflow", "every run tracked"],
  ["Test", "unseen countries"],
  ["Registry", "final model logged"],
];

export default function Hero({ results }) {
  const final = results?.final_model;
  return (
    <section id="top" className="hero">
      <div className="container">
        <p className="eyebrow">Programming for AI · Project 3</p>
        <h1 className="hero-title">PyTorch<br /><span>+ MLflow</span></h1>
        <p className="hero-text">
          The same question as before, answered with a neural network: can a country's economy predict how many of its people
          are online? Optuna tunes the network, and MLflow keeps a record of every experiment and the final model.
        </p>

        {final && (
          <ul className="hero-stats">
            <li>
              <strong><Counter value={final.test.mae} digits={1} /> pts</strong>
              <span>test error (MAE) of the network on unseen countries</span>
            </li>
            <li>
              <strong><Counter value={final.reference_gbm_test.mae} digits={1} /> pts</strong>
              <span>test error of our Project 2 gradient boosting model on the same countries</span>
            </li>
            <li>
              <strong><Counter value={results.mlflow.runs_total} digits={0} /></strong>
              <span>runs tracked in MLflow ({results.mlflow.runs_by_kind["optuna-trial"]} of them Optuna trials)</span>
            </li>
          </ul>
        )}

        <ol className="flow" aria-label="The steps of the project">
          {NODES.map(([title, note], i) => (
            <li key={title} style={{ "--i": i }}>
              <span className="flow-dot" aria-hidden="true">{i + 1}</span>
              <strong>{title}</strong>
              <small>{note}</small>
            </li>
          ))}
        </ol>
      </div>
      <a href="#checklist" className="scroll-hint" aria-label="Scroll to the checklist"><span>Scroll</span><i /></a>
    </section>
  );
}
