import { fmt } from "../utils.js";
import Reveal from "./Reveal.jsx";

export default function DatasetSection({ results }) {
  const d = results.dataset;
  const s = results.split;
  const stats = [
    ["Rows loaded", d.rows_loaded],
    ["Rows used", d.rows_used],
    ["Countries", d.countries],
    ["Years", `${d.years[0]}–${d.years[1]}`],
    ["Training rows", s.n_train_rows],
    ["Test rows", s.n_test_rows],
  ];

  return (
    <section id="dataset" className="section">
      <div className="container">
        <Reveal>
          <p className="kicker">10 · Data</p>
          <h2>Dataset and split</h2>
          <p className="section-lead">
            {results.metadata.data_source}. Target: <code>{results.metadata.target}</code>
            (share of the population using the internet). Split: {s.method}, seed {s.random_state}, about {Math.round(s.test_size * 100)} % of countries held out.
          </p>
        </Reveal>

        <div className="grid-6">
          {stats.map(([label, value], i) => (
            <Reveal key={label} delay={i * 50}>
              <div className="panel metric small"><div className="stat-label">{label}</div><div className="stat-value">{value}</div></div>
            </Reveal>
          ))}
        </div>

        <div className="grid-2">
          <Reveal>
            <div className="panel pad">
              <h3>Training countries ({s.train_countries.length})</h3>
              <ul className="chips">{s.train_countries.map((c) => <li key={c}>{c}</li>)}</ul>
            </div>
          </Reveal>
          <Reveal delay={80}>
            <div className="panel pad">
              <h3>Test countries ({s.test_countries.length})</h3>
              <ul className="chips gold">{s.test_countries.map((c) => <li key={c}>{c}</li>)}</ul>
              <p className="chart-note">
                Whole countries are held out: a random row split would put a country's early years in training and its later
                years in the test set, and the score would look better than it is.
              </p>
            </div>
          </Reveal>
        </div>

        <Reveal>
          <div className="panel pad care-note">
            <h3>Read with care</h3>
            <ul>
              <li>The data is small ({d.rows_used} rows, {d.countries} countries), so scores vary a lot with which countries are held out.</li>
              <li>The model finds associations; it does not show that income causes internet adoption.</li>
              <li>"Year" is an input, so the model is not a forecast of future years (a network can drift unpredictably outside the years and income levels it saw).</li>
              <li>Results describe these countries and years only.</li>
            </ul>
          </div>
        </Reveal>
      </div>
    </section>
  );
}
