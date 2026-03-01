from __future__ import annotations

import argparse
import json
import logging
import os
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from training.pipeline import (
    FEATURE_COLUMNS,
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
    build_training_pipeline,
    load_dataset,
    split_dataset,
)

logger = logging.getLogger("training")
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and register the diabetes classifier with MLflow.",
    )
    parser.add_argument("--data-path", type=str, default="data/data2.csv")
    parser.add_argument("--tracking-uri", type=str, default="http://127.0.0.1:5000")
    parser.add_argument(
        "--experiment-name",
        type=str,
        default="diabetes-classification",
    )
    parser.add_argument(
        "--registered-model-name",
        type=str,
        default="diabetes-classifier",
    )
    parser.add_argument("--output-model-path", type=str, default="models/model.pkl")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def set_model_alias_to_latest(
    model_name: str,
    alias: str,
    tracking_uri: str,
) -> str | None:
    try:
        from mlflow.tracking import MlflowClient
    except ImportError:
        return None

    client = MlflowClient(tracking_uri=tracking_uri)
    versions = client.search_model_versions(f"name='{model_name}'")
    if not versions:
        return None

    latest_version = sorted(versions, key=lambda item: int(item.version))[-1]
    client.set_registered_model_alias(model_name, alias, latest_version.version)
    return latest_version.version


def build_metrics(y_true: Any, y_pred: Any, y_scores: Any) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label=POSITIVE_LABEL),
        "recall": recall_score(y_true, y_pred, pos_label=POSITIVE_LABEL),
        "f1": f1_score(y_true, y_pred, pos_label=POSITIVE_LABEL),
        "roc_auc": roc_auc_score((y_true == POSITIVE_LABEL).astype(int), y_scores),
    }


def main() -> None:
    args = parse_args()

    import mlflow
    import mlflow.sklearn
    from mlflow.models import infer_signature

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment_name)

    data = load_dataset(args.data_path)
    bundle = split_dataset(
        data,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    pipeline = build_training_pipeline(random_state=args.random_state)

    output_model_path = Path(args.output_model_path)
    output_model_path.parent.mkdir(parents=True, exist_ok=True)

    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(exist_ok=True)

    run_name = "diabetes-logreg-training"
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(
            {
                "author": os.getenv("USER", os.getenv("USERNAME", "unknown")),
                "challenge": "mioti-mlops-challenge",
                "dataset": Path(args.data_path).name,
                "model_family": "LogisticRegression",
                "pipeline": "StandardScaler+LogisticRegression",
                "framework": "scikit-learn",
            }
        )
        mlflow.log_params(
            {
                "test_size": args.test_size,
                "random_state": args.random_state,
                "feature_count": len(FEATURE_COLUMNS),
                "features": ",".join(FEATURE_COLUMNS),
                "solver": "lbfgs",
                "max_iter": 2000,
                "class_balance_train": json.dumps(Counter(bundle.y_train)),
                "class_balance_test": json.dumps(Counter(bundle.y_test)),
            }
        )

        pipeline.fit(bundle.X_train, bundle.y_train)
        y_pred = pipeline.predict(bundle.X_test)
        y_prob = pipeline.predict_proba(bundle.X_test)[:, 1]
        metrics = build_metrics(bundle.y_test, y_pred, y_prob)
        mlflow.log_metrics(metrics)

        confusion = confusion_matrix(
            bundle.y_test,
            y_pred,
            labels=[NEGATIVE_LABEL, POSITIVE_LABEL],
        )
        confusion_payload = {
            "labels": [NEGATIVE_LABEL, POSITIVE_LABEL],
            "matrix": confusion.tolist(),
        }
        classification_payload = classification_report(
            bundle.y_test,
            y_pred,
            output_dict=True,
        )
        training_summary = {
            "run_id": run.info.run_id,
            "registered_model_name": args.registered_model_name,
            "metrics": {key: round(value, 6) for key, value in metrics.items()},
        }
        feature_schema = {
            "features": FEATURE_COLUMNS,
            "target": "class",
        }

        metrics_path = artifacts_dir / "metrics.json"
        report_path = artifacts_dir / "classification_report.json"
        confusion_path = artifacts_dir / "confusion_matrix.json"
        summary_path = artifacts_dir / "training_summary.json"
        schema_path = artifacts_dir / "feature_schema.json"

        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        report_path.write_text(
            json.dumps(classification_payload, indent=2),
            encoding="utf-8",
        )
        confusion_path.write_text(
            json.dumps(confusion_payload, indent=2),
            encoding="utf-8",
        )
        summary_path.write_text(
            json.dumps(training_summary, indent=2),
            encoding="utf-8",
        )
        schema_path.write_text(json.dumps(feature_schema, indent=2), encoding="utf-8")

        for artifact_path in [
            metrics_path,
            report_path,
            confusion_path,
            summary_path,
            schema_path,
        ]:
            mlflow.log_artifact(str(artifact_path), artifact_path="reports")

        signature_frame = bundle.X_test.astype("float64")
        input_example = signature_frame.head(3)
        signature = infer_signature(signature_frame, pipeline.predict(signature_frame))

        model_info = mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="model",
            signature=signature,
            input_example=input_example,
            registered_model_name=args.registered_model_name,
        )

        joblib.dump(pipeline, output_model_path)
        mlflow.log_artifact(str(output_model_path), artifact_path="models_pickle")

        latest_version = set_model_alias_to_latest(
            args.registered_model_name,
            alias="champion",
            tracking_uri=args.tracking_uri,
        )

        logger.info("Training completed successfully")
        logger.info("Run ID: %s", run.info.run_id)
        logger.info("Local model exported to: %s", output_model_path)
        logger.info("Logged model URI: %s", model_info.model_uri)
        if latest_version is not None:
            logger.info("Registered model version: %s", latest_version)
            logger.info(
                "Champion URI: models:/%s@champion",
                args.registered_model_name,
            )
        logger.info("Metrics: %s", {key: round(value, 4) for key, value in metrics.items()})


if __name__ == "__main__":
    main()
