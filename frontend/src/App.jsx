import { useCallback, useEffect, useState } from "react";
import { DATA_URL } from "./config.js";
import Header from "./components/Header.jsx";
import Hero from "./components/Hero.jsx";
import Checklist from "./components/Checklist.jsx";
import NetworkSection from "./components/NetworkSection.jsx";
import TuningSection from "./components/TuningSection.jsx";
import TrainingSection from "./components/TrainingSection.jsx";
import MlflowSection from "./components/MlflowSection.jsx";
import TestSection from "./components/TestSection.jsx";
import DriversSection from "./components/DriversSection.jsx";
import CountriesSection from "./components/CountriesSection.jsx";
import WhatIfSection from "./components/WhatIfSection.jsx";
import DatasetSection from "./components/DatasetSection.jsx";
import Team from "./components/Team.jsx";
import Footer from "./components/Footer.jsx";
import { ErrorState, LoadingState, SetupState } from "./components/States.jsx";

// Reads the file written by the Python project (python main.py).
async function fetchResults() {
  const response = await fetch(DATA_URL, { cache: "no-cache" });
  if (response.status === 404) return { status: "setup" };
  if (!response.ok) throw new Error(`The server answered with HTTP ${response.status}.`);

  let data;
  try {
    data = JSON.parse(await response.text());
  } catch {
    return { status: "setup" };        // the dev server returns an HTML page when the file is missing
  }
  const needed = ["checklist", "final_model", "trials", "curves", "mlflow", "comparison", "test_predictions", "leave_one_country_out", "whatif", "dataset", "split"];
  const missing = needed.filter((key) => !(key in data));
  if (missing.length) throw new Error(`The results file is missing: ${missing.join(", ")}.`);
  return { status: "ready", data };
}

export default function App() {
  const [state, setState] = useState({ status: "loading" });

  const load = useCallback(() => {
    setState({ status: "loading" });
    fetchResults().then(setState).catch((error) => setState({ status: "error", message: error.message }));
  }, []);

  useEffect(() => { load(); }, [load]);

  const ready = state.status === "ready";
  const results = ready ? state.data : null;

  return (
    <>
      <div className="bg-glow" aria-hidden="true" />
      <div className="page">
        <Header ready={ready} />
        <main>
          <Hero results={results} />
          {state.status === "loading" && <LoadingState />}
          {state.status === "error" && <ErrorState message={state.message} onRetry={load} />}
          {state.status === "setup" && <SetupState />}
          {ready && (
            <>
              <Checklist results={results} />
              <NetworkSection results={results} />
              <TuningSection results={results} />
              <TrainingSection results={results} />
              <MlflowSection results={results} />
              <TestSection results={results} />
              <DriversSection results={results} />
              <CountriesSection results={results} />
              <WhatIfSection results={results} />
              <DatasetSection results={results} />
            </>
          )}
          <Team />
        </main>
        <Footer />
      </div>
    </>
  );
}
