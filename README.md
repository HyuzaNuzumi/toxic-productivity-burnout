
# Toxic Productivity & Burnout Detection

A Machine Learning project for analyzing behavioral patterns related to toxic productivity and burnout risk using CatBoost, SHAP, and Shiny for Python.

## Overview

This project aims to develop an interpretable Machine Learning system that analyzes productivity and work-related behavioral indicators to estimate burnout risk levels.

The system combines:

- **CatBoost** for machine learning classification.
- **SHAP** for model interpretability and feature contribution analysis.
- **Shiny for Python** for interactive prediction and visualization.
- **Google Colab** for model development and experimentation.

## Project Objectives

1. Analyze behavioral indicators associated with productivity and burnout risk.
2. Develop a multiclass classification model using CatBoost.
3. Explain model predictions using SHAP.
4. Provide an interactive What-If Simulator.
5. Present model evaluation and performance transparently.

## Project Architecture

The project follows a modular architecture:

| Component | Responsibility |
|---|---|
| `notebooks/` | Experiments and development workflows |
| `src/` | Reusable Machine Learning modules |
| `configs/` | Model and feature configurations |
| `tests/` | Unit and integration tests |
| `app/` | Shiny application |
| `docs/` | Technical documentation |

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- CatBoost
- SHAP
- Pandera
- Yellowbrick
- Shiny for Python
- Pytest

## Development Workflow

1. Dataset acquisition
2. Data understanding and exploratory analysis
3. Data validation and cleaning
4. Feature engineering
5. CatBoost model training
6. Model evaluation
7. SHAP analysis
8. Artifact management
9. Shiny application integration

## Repository Setup

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/toxic-productivity-burnout.git
cd toxic-productivity-burnout
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment:

Linux/macOS:

```bash
source .venv/bin/activate
```

Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Dataset and Model Artifacts

Raw datasets, processed datasets, trained models, and experiment artifacts are stored separately from the public source code repository.

These resources are managed through Google Drive during development.

## Project Status

**Status:** Initial Development

The dataset selection, feature definitions, target labels, and model configurations are subject to validation and refinement during development.

## Responsible Use

This project is intended for research, educational, and analytical purposes.

Model predictions represent patterns learned from the available dataset. They should not be interpreted as medical diagnoses or definitive assessments of an individual's psychological condition.

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.
