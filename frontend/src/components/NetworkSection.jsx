import { SETTING_LABEL, fmt } from "../utils.js";
import Reveal from "./Reveal.jsx";

const STEPS = [
  "fill gaps with the median of the training rows",
  "log1p for GDP per capita, arcsinh for inflation",
  "scale each column to mean 0, spread 1",
];

function Layer({ layer }) {
  const shown = Math.min(layer.units, 12);
  return (
    <div className="layer">
      <div className="neurons" aria-hidden="true">
        {Array.from({ length: shown }, (_, i) => <span key={i} className="neuron" />)}
      </div>
      <strong>{layer.type}</strong>
      <small>
        {layer.units} {layer.units === 1 ? "unit" : "units"}
        {layer.activation ? ` · ${layer.activation}` : ""}
        {layer.dropout ? ` · dropout ${layer.dropout}` : ""}
      </small>
    </div>
  );
}

export default function NetworkSection({ results }) {
  const model = results.final_model;
  const { layers, parameters } = model.architecture;
  const p = model.params;
  const rows = results.dataset;

  return (
    <section id="network" className="section">
      <div className="container">
        <Reveal>
          <p className="kicker">02 · The PyTorch model</p>
          <h2>A small network with {parameters} parameters</h2>
          <p className="section-lead">
            Only {rows.rows_used} rows are available, so a big network would just memorise them. Optuna chose the size; the picture below
            is the network it found. The preprocessing is part of the saved model, so it takes the four raw columns as they are.
          </p>
        </Reveal>

        <Reveal>
          <div className="panel net-diagram">
            <div className="net-col">
              <h3>Raw inputs</h3>
              <ul className="chips">
                {results.metadata.features.map((f) => <li key={f}>{results.metadata.feature_labels[f]}</li>)}
              </ul>
              <p className="muted">Target: {results.metadata.target}</p>
            </div>
            <div className="pipe-arrow" aria-hidden="true">→</div>
            <div className="net-col">
              <h3>Preprocessing (inside the model)</h3>
              <ol className="steps-list">{STEPS.map((s) => <li key={s}>{s}</li>)}</ol>
              <p className="muted">Medians, means and spreads come from the training countries only.</p>
            </div>
            <div className="pipe-arrow" aria-hidden="true">→</div>
            <div className="net-col layers">
              <h3>Network</h3>
              <div className="layer-row">
                {layers.map((layer, i) => <Layer key={i} layer={layer} />)}
              </div>
            </div>
          </div>
        </Reveal>

        <div className="grid-2">
          <Reveal>
            <div className="panel pad">
              <h3>Settings of the final network</h3>
              <table className="compact">
                <tbody>
                  {Object.entries(SETTING_LABEL).map(([key, label]) => (
                    <tr key={key}><td>{label}</td><td className="num">{typeof p[key] === "number" && !Number.isInteger(p[key]) ? Number(p[key]).toPrecision(3) : String(p[key])}</td></tr>
                  ))}
                </tbody>
              </table>
              <p className="chart-note">Optimizer: Adam. Seed fixed at 42, so the same code gives the same network every time.</p>
            </div>
          </Reveal>
          <Reveal delay={100}>
            <div className="panel pad">
              <h3>Why these design choices</h3>
              <ul className="plain-list">
                <li><strong>Standardised target.</strong> The network learns internet use on a scale around 0; the model multiplies it back to percentages.</li>
                <li><strong>Log transforms.</strong> GDP per capita runs from a few hundred to nearly 100,000 dollars. On a log scale the differences are comparable.</li>
                <li><strong>Dropout and weight decay.</strong> Both discourage the network from memorising the {rows.rows_used} rows.</li>
                <li><strong>Missing values.</strong> {Object.entries(rows.missing_feature_values).filter(([, n]) => n > 0).map(([f, n]) => `${results.metadata.feature_labels[f]} (${n})`).join(", ") || "None"} filled with the training median.
                  {" "}{rows.rows_dropped_no_target} rows without an internet-use value were removed.</li>
              </ul>
            </div>
          </Reveal>
        </div>
      </div>
    </section>
  );
}
