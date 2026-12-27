"""Settings shared by every module of the project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Input: the cleaned dataset produced by our VentureMap ETL pipeline (World Bank data).
DATA_PATH = PROJECT_ROOT / "data" / "venturemap_clean.csv"

# Outputs
REPORTS_DIR = PROJECT_ROOT / "reports"
METRICS_PATH = REPORTS_DIR / "metrics.json"
RUNS_TABLE_PATH = REPORTS_DIR / "mlflow_runs.csv"
WEB_RESULTS_PATH = PROJECT_ROOT / "frontend" / "public" / "data" / "nn_results.json"

# MLflow keeps its runs in a small SQLite file and its saved models in a folder.
# Both are created on the first run (python main.py) and stay on the local laptop.
MLFLOW_DB_PATH = PROJECT_ROOT / "mlflow.db"
MLFLOW_TRACKING_URI = "sqlite:///" + MLFLOW_DB_PATH.as_posix()
MLFLOW_ARTIFACT_DIR = PROJECT_ROOT / "mlartifacts"
EXPERIMENT_NAME = "venturemap-internet-nn"
REGISTERED_MODEL_NAME = "venturemap-internet-nn"
MODEL_ALIAS = "champion"

# What we predict and what we predict it from
TARGET = "internet_users_pct"
FEATURES = ["gdp_per_capita_usd", "gdp_growth_pct", "inflation_pct", "year"]
GROUP_COLUMN = "country_code"                      # rows of one country always stay together
ID_COLUMNS = ["country_code", "country_name", "year"]

FEATURE_LABELS = {
    "gdp_per_capita_usd": "GDP per capita (US$)",
    "gdp_growth_pct": "GDP growth (%)",
    "inflation_pct": "Inflation (%)",
    "year": "Year",
}

# Evaluation settings
TEST_SIZE = 0.2        # share of countries held out for the final test
RANDOM_STATE = 42      # fixed seed so every run gives the same split and the same model
CV_FOLDS = 5           # cross-validation folds inside the training countries
N_TRIALS = 30          # Optuna trials

# Settings of the Project 2 model (gradient boosting). We re-fit it here so the neural
# network is compared with it on exactly the same split.
REFERENCE_GBM_PARAMS = {"learning_rate": 0.05, "max_depth": 2, "n_estimators": 100}
