# Diabetes MLflow API Challenge

[![CI](https://github.com/Isaac5Tayfur/diabetes-mlflow-fastapi-challenge/actions/workflows/ci.yml/badge.svg)](https://github.com/Isaac5Tayfur/diabetes-mlflow-fastapi-challenge/actions)

This repository presents a structured machine learning workflow for diabetes classification, combining experiment tracking with MLflow and a production-style inference API built with FastAPI.

The project intentionally preserves the simplicity of the original analytical workflow while introducing robust engineering practices commonly used in applied machine learning systems.

## Quick Start (Recommended)

```bash
make sync

# Start MLflow (required for the default training setup)
uv run mlflow server \
  --backend-store-uri sqlite:///mlflow.db \
  --default-artifact-root ./mlartifacts \
  --host 127.0.0.1 \
  --port 5000

make train
make api
```

## Overview

The system consists of two clearly separated components:

- **Training pipeline**  
  Responsible for dataset loading, preprocessing, model training, evaluation, and MLflow experiment tracking.

- **Inference API**  
  A FastAPI application providing secure and validated prediction endpoints, operational health checks, and lightweight monitoring.

This separation reflects a typical lifecycle where model development and model serving evolve independently.

## Key Features

- MLflow experiment tracking and model registration
- Reproducible training pipeline
- FastAPI inference service with API Key security
- Strict input validation using Pydantic
- Warm model loading and singleton inference
- Health and metrics endpoints for observability
- Structured logging with request tracing
- Automated testing, linting and type checking
- Reproducible environments using `uv`
- Continuous Integration with GitHub Actions

## Final repository structure

```text
.
├── .github/
│   └── workflows/
│       └── ci.yml
├── api/
│   ├── app.py
│   ├── config.py
│   ├── logging_utils.py
│   ├── model_loader.py
│   ├── monitoring.py
│   ├── schemas.py
│   └── security.py
├── data/
│   └── data2.csv
├── models/
│   └── .gitkeep
├── tests/
│   ├── conftest.py
│   └── test_api.py
├── training/
│   ├── pipeline.py
│   └── train.py
├── .env.example
├── .gitignore
├── .pre-commit-config.yaml
├── Makefile
├── pyproject.toml
├── uv.lock
└── README.md
```

## Architecture flow

```text
Data → Training Pipeline → MLflow Tracking + model artifact → FastAPI Inference API (/predict)
```

## Installation

Clone the repository and install dependencies:

```bash
make sync
```

This command creates an isolated environment and installs all required dependencies using `uv`.

### Makefile shortcuts (recommended workflow)

```bash
make sync      # install dependencies (uv sync --locked --dev)
make train     # train model + log to MLflow + export models/model.pkl
make api       # start FastAPI server (reload depends on ENVIRONMENT)
make test      # run pytest suite
make lint      # run ruff linting
make typecheck # run mypy static typing checks
make check     # lint + typecheck + tests
```

## Environment Configuration

Create a local configuration file:

```bash
cp .env.example .env
```

Example configuration:

```
API_KEY=change-me-in-production
ENVIRONMENT=development
MODEL_SOURCE=local
LOCAL_MODEL_PATH=models/model.pkl
```

## Training the Model

> **Note**
> The default training configuration logs experiments to an MLflow tracking server.
> Please start MLflow first (see the **MLflow (tracking + UI)** section below)
> before running `make train`.

Run the training pipeline:

```bash
make train
```

This step:

* trains the classification model
* logs parameters and metrics to MLflow
* stores artifacts locally
* exports a reusable model file

## Running the API

Start the FastAPI service:

```bash
make api
```

Interactive documentation:

* [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

| Method | Endpoint   | Protected | Description |
|--------|------------|-----------|-------------|
| GET    | `/`        | No        | Service information |
| GET    | `/health`  | No        | Readiness and model status |
| GET    | `/metrics` | Yes       | In-memory monitoring metrics |
| POST   | `/predict` | Yes       | Secure diabetes prediction |

Automatic reload is enabled when `ENVIRONMENT=development`.

## Example API Usage

Example prediction request using curl:

### Request

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: change-me-in-production" \
  -d '{
        "preg": 6,
        "plas": 148,
        "pres": 72,
        "skin": 35,
        "insu": 0,
        "mass": 33.6,
        "pedi": 0.627,
        "age": 50
      }'
```

### Response

```json
{
  "request_id": "demo-request-001",
  "timestamp_utc": "2026-02-28T17:00:00.000000+00:00",
  "latency_ms": 3.0124,
  "prediction": {
    "label": "tested_positive",
    "probability_positive": 0.713245,
    "probability_negative": 0.286755
  },
  "model": {
    "source": "local",
    "name": "model",
    "version": null,
    "uri": "models/model.pkl",
    "loaded_at_utc": "2026-02-28T16:58:10.000000+00:00"
  },
  "input_quality": {
    "warning_count": 1,
    "warnings": [
      "insu=0 is unusual and often behaves like a missing value in this dataset"
    ]
  }
}
```

## MLflow (tracking + UI)

The training script logs runs and registers models in MLflow.

### Start MLflow (required for default training setup)

In a separate terminal, run:

```bash
uv run mlflow server \
  --backend-store-uri sqlite:///mlflow.db \
  --default-artifact-root ./mlartifacts \
  --host 127.0.0.1 \
  --port 5000
```

Then open the UI in your browser:

```
http://127.0.0.1:5000
```

### Serving from MLflow Model Registry (optional)

To make the API load the model from MLflow instead of `model.pkl`, set in your `.env`:

```
MODEL_SOURCE=mlflow
MLFLOW_TRACKING_URI=http://127.0.0.1:5000
MLFLOW_MODEL_URI=models:/diabetes-classifier@champion
```

Then run:

```bash
make api
```

## Quality Checks

Run all validation steps:

```bash
make check
```

This executes:

* linting (`ruff`)
* static type checking (`mypy`)
* automated tests (`pytest`)

## Reproducibility

The project relies on:

* locked dependencies
* isolated environments
* explicit configuration
* deterministic training outputs

allowing consistent execution across operating systems.

## License

This project is released under the MIT License.
