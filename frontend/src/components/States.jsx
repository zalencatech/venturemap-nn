export function LoadingState() {
  return (
    <div className="container state-box" role="status" aria-live="polite">
      <div className="spinner" aria-hidden="true" />
      <p>Loading results…</p>
    </div>
  );
}

export function ErrorState({ message, onRetry }) {
  return (
    <div className="container">
      <div className="panel state-card state-error" role="alert">
        <h2>The results could not be loaded</h2>
        <p>{message}</p>
        <button className="button" onClick={onRetry}>Try again</button>
      </div>
    </div>
  );
}

export function SetupState() {
  return (
    <div className="container">
      <div className="panel state-card">
        <h2>No results found yet</h2>
        <p>
          This site only shows numbers produced by the Python project. The file
          <code>frontend/public/data/nn_results.json</code> does not exist yet, and no sample numbers are shown instead.
        </p>
        <p>Create it from the project folder:</p>
        <pre>{`pip install torch mlflow optuna pandas scikit-learn pytest
python main.py`}</pre>
        <p>Then commit the new file to GitHub; the site updates after the next deployment.</p>
      </div>
    </div>
  );
}
