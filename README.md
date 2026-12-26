# VentureMap Neural — PyTorch + MLflow

Programming for AI · Project 3

We train a small PyTorch neural network on our VentureMap data, tune it with Optuna, track every experiment with MLflow,
register the final model in MLflow and show the results in a web app.

## Problem

Same question as Project 2, answered with a neural network: can a country's economic indicators predict the share of its
population that uses the internet?

- **Target:** `internet_users_pct` (individuals using the internet, % of population)
- **Inputs:** GDP per capita (US$), GDP growth (%), inflation (%), year
- **Data:** World Bank World Development Indicators for 25 countries, 2015–2024, collected by our Project 1 ETL pipeline and
  stored in `data/venturemap_clean.csv`. 250 rows; 3 have no internet-use value and are removed, leaving 247.

## Assignment checklist

| Requirement | Where it is done |
|---|---|
| Runs on the student's own laptop | CPU only; `python main.py` takes about 80 seconds |
| Student's own commits on GitHub | each member committed their own files (see the table below) |
| PyTorch model trains | `src/model.py` (network), `src/train.py` (training loop) |
| Runs visible in the MLflow UI | `src/tuning.py` logs every Optuna trial as a run; `main.py` logs the others |
| Final model logged in MLflow | `src/tracking.py` logs, registers and reloads the model |

## How the project works

1. **Split by country.** 20 countries train and tune, 5 are held out for the final test (seed 42). Whole countries are held
   out because neighbouring years of one country look alike.
2. **Network.** Preprocessing (median fill, `log1p` for GDP, `arcsinh` for inflation, scaling) is a PyTorch module placed in
   front of the network, so the model that MLflow stores takes the four raw columns directly.
3. **Optuna.** 30 trials search the number of layers, units, dropout, learning rate, weight decay, batch size, epochs and loss
   function. Each trial is scored with 5-fold `GroupKFold` cross-validation on the training countries only and is logged to
   MLflow as a child run with its settings, scores and loss curves.
4. **Final model.** The best settings are trained on all training countries and scored once on the test countries.
5. **MLflow.** The model is logged with a signature, registered as `venturemap-internet-nn` with the alias `champion`,
   loaded back and checked to give identical predictions.
6. **Comparison.** A mean baseline and our Project 2 gradient boosting model (fitted again with its tuned settings) are scored
   on the same test countries and logged as runs too.
7. **Extra checks for the website:** permutation importance, leave-one-country-out over all 25 countries, retraining with five
   other seeds, and a grid of predictions for the what-if explorer.

## Results (from our run, seed 42)

| | MAE (points) | RMSE (points) | R² |
|---|---|---|---|
| Neural network on 5 test countries | 10.6 | 12.8 | 0.73 |
| Gradient boosting (Project 2 settings) on the same countries | 13.6 | 17.4 | 0.51 |
| Baseline (training average) | 24.4 | 29.5 | −0.41 |
| Neural network, leave-one-country-out, all 25 countries | 6.8 | 8.7 | 0.87 |

Best cross-validated MAE during tuning: 5.21. Best settings: one hidden layer of 16 units, dropout 0.2, learning rate 0.0061,
weight decay 0.0005, batch size 32, 150 epochs, Huber loss (97 parameters).

What we observed:

- The network beats the baseline clearly and scores better than the gradient boosting model on these five countries.
  Five countries is a small test set, so we read the gap as indicative only. Project 2 recorded 13.2 for gradient boosting;
  the 13.6 here comes from fitting it again in this project.
- Retraining the network with five other random seeds gave a test MAE of 10.3 ± 0.2, so the result does not depend on one
  lucky start.
- Viet Nam (20.1 points) and Egypt (11.4) are the hardest test countries, as in Project 2.
- GDP per capita is by far the most important input (shuffling it raises the test error by about 13 points; year about 4).
  GDP growth and inflation add nothing.
- Optuna's best trial was the last of the 30, so a longer search might find slightly better settings. We kept the search at
  30 trials.

## Limitations

- Small dataset (247 usable rows, 25 countries); results change with which countries are held out.
- The model finds associations. It does not show that income causes internet adoption.
- Year is an input, so this is not a forecast of future years.
- The MLflow database (`mlflow.db`) and saved models (`mlartifacts/`) are created on your own laptop when you run
  `python main.py` and are not stored in the repository. Each run of `main.py` adds new runs to the same experiment.
  The website shows a snapshot of one clean run.

## Project structure

```
README.md
main.py                      runs the whole project
pytest.ini
data/venturemap_clean.csv    cleaned dataset from Project 1
src/
  config.py                  paths, column names, seeds, MLflow names
  data.py                    loading, dropping rows without target, split by country
  features.py                preprocessing as a PyTorch module
  model.py                   the network and the wrapper that is saved
  train.py                   training loop, metrics, cross-validation
  tuning.py                  Optuna search, logged to MLflow
  tracking.py                MLflow set-up, model logging, registry, reload
  evaluate.py                baselines, importance, leave-one-country-out, what-if grid
  export_results.py          writes the results file for the website
tests/                       40 tests on synthetic data (no download needed)
reports/                     metrics.json and mlflow_runs.csv written by main.py
frontend/                    React + Vite website (deployed on Vercel)
```

## Run it

Python 3.10 or newer.

```
pip install torch mlflow optuna pandas scikit-learn pytest
python -m pytest -q
python main.py
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open http://127.0.0.1:5000 to see the runs (experiment `venturemap-internet-nn`) and the registered model under *Models*.
`main.py` also rewrites `frontend/public/data/nn_results.json`, which the website reads.

## Website

```
cd frontend
npm install
npm run dev
```

On Vercel: import the repository, set **Root Directory** to `frontend`, framework **Vite**, and deploy. The site reads
`frontend/public/data/nn_results.json` and shows only numbers produced by `main.py`.

## Team

| Student | Part | Files |
|---|---|---|
| Azwer Ullah Khan (2025-AI-94) | website, README, deployment | `frontend/`, `README.md`, `.gitignore` |
| Adan Qasir Abbas (2025-AI-192) | data and split | `data/`, `src/config.py`, `src/data.py`, `tests/test_data.py` |
| M. Haris (2025-AI-228) | preprocessing, network, training loop | `src/features.py`, `src/model.py`, `src/train.py` |
| Zainab Irshad (2025-AI-76) | Optuna, MLflow, evaluation, main | `src/tuning.py`, `src/tracking.py`, `src/evaluate.py`, `src/export_results.py`, `main.py` |
