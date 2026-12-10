
"""
Project configuration for Toxic Productivity & Burnout Detection.

This module centralizes project paths and experiment settings.
It supports local development and Google Colab environments.
"""

from pathlib import Path
import os


# ============================================================
# PROJECT ROOT
# ============================================================

# Locate the project root based on this file's location.
PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ============================================================
# ENVIRONMENT CONFIGURATION
# ============================================================

# Default environment is local.
# Set PROJECT_ENV=colab when running in Google Colab.
PROJECT_ENV = os.getenv("PROJECT_ENV", "local").lower()

if PROJECT_ENV not in {"local", "colab"}:
    raise ValueError(
        f"Unsupported PROJECT_ENV: {PROJECT_ENV}. "
        "Use 'local' or 'colab'."
    )


# ============================================================
# STORAGE ROOT
# ============================================================

# Local storage uses the repository directory.
# Colab can override this path using PROJECT_STORAGE_ROOT.
DEFAULT_STORAGE_ROOT = PROJECT_ROOT

STORAGE_ROOT = Path(
    os.getenv("PROJECT_STORAGE_ROOT", str(DEFAULT_STORAGE_ROOT))
).expanduser().resolve()


# ============================================================
# DATA DIRECTORIES
# ============================================================

DATA_DIR = STORAGE_ROOT / "data"

RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
QUARANTINE_DATA_DIR = DATA_DIR / "quarantine"


# ============================================================
# ARTIFACT DIRECTORIES
# ============================================================

ARTIFACTS_DIR = STORAGE_ROOT / "artifacts"

MODEL_DIR = ARTIFACTS_DIR / "models"
EXPLAINER_DIR = ARTIFACTS_DIR / "explainers"
PLOT_DIR = ARTIFACTS_DIR / "plots"
REPORT_DIR = ARTIFACTS_DIR / "reports"


# ============================================================
# PROJECT CONFIGURATION DIRECTORIES
# ============================================================

CONFIG_DIR = PROJECT_ROOT / "configs"
FEATURE_SCHEMA_PATH = CONFIG_DIR / "feature_schema.json"


# ============================================================
# NOTEBOOK DIRECTORY
# ============================================================

NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"


# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

RANDOM_STATE = 42

TEST_SIZE = 0.20

CV_FOLDS = 5

MODEL_NAME = "catboost"

TASK_TYPE = "multiclass_classification"


# ============================================================
# DIRECTORY INITIALIZATION
# ============================================================

def create_project_directories() -> None:
    """
    Create required data and artifact directories.

    This function does not create directories automatically
    during module import. Call it explicitly when needed.
    """

    directories = [
        RAW_DATA_DIR,
        INTERIM_DATA_DIR,
        PROCESSED_DATA_DIR,
        QUARANTINE_DATA_DIR,
        MODEL_DIR,
        EXPLAINER_DIR,
        PLOT_DIR,
        REPORT_DIR,
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
