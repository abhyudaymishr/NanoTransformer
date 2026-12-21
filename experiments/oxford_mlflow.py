"""Replay the published Oxford training history in a local MLflow dashboard."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "oxford-metrics.json"
STORE = ROOT / "artifacts" / "oxford-report"
NAME = "NanoTransformer-Oxford"


def validate(report):
    epochs = report["epochs"]
    scores = report["metrics"]
    if len(epochs) != int(report["params"]["max_epochs"]) or not epochs:
        raise ValueError("Incomplete training history")
    best = min(range(len(epochs)), key=lambda i: epochs[i]["val_loss"])
    if best + 1 != scores["best_epoch"] or not math.isclose(
        epochs[best]["val_loss"], scores["checkpoint_val_loss"], abs_tol=0.00006
    ):
        raise ValueError("Checkpoint does not match the best validation epoch")
    for model in ("baseline", "checkpoint"):
        for split in ("val", "test"):
            prefix = f"{model}_{split}"
            if not math.isclose(math.exp(scores[prefix + "_loss"]), scores[prefix + "_ppl"]):
                raise ValueError(f"Inconsistent perplexity for {prefix}")


def replay(store=STORE):
    from mlflow.tracking import MlflowClient

    report = json.loads(REPORT.read_text())
    validate(report)
    store = store.resolve()
    store.mkdir(parents=True, exist_ok=True)
    client = MlflowClient(tracking_uri=f"sqlite:///{store / 'mlflow.db'}")
    location = (store / "artifacts").as_uri()
    experiment = client.get_experiment_by_name(NAME)
    if experiment and experiment.artifact_location.rstrip("/") != location:
        raise ValueError("Expected a local artifact store")
    eid = experiment.experiment_id if experiment else client.create_experiment(
        NAME, artifact_location=location
    )
    digest = hashlib.sha256(REPORT.read_bytes()).hexdigest()
    existing = client.search_runs(
        [eid], f"tags.report_sha256 = '{digest}' AND attributes.status = 'FINISHED'"
    )
    if existing:
        return existing[0].info.run_id

    tags = {"mlflow.runName": "Oxford 2011 · metrics replay", "report_sha256": digest}
    rid = client.create_run(eid, tags=tags).info.run_id
    try:
        for key, value in report["params"].items():
            client.log_param(rid, key, value)
        for step, epoch in enumerate(report["epochs"], 1):
            for key, value in epoch.items():
                client.log_metric(rid, key, value, step=step)
        for key, value in report["metrics"].items():
            client.log_metric(rid, key, value)
        client.log_artifact(rid, str(REPORT))
        client.set_terminated(rid)
    except Exception:
        client.set_terminated(rid, status="FAILED")
        raise
    return rid


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate without MLflow")
    if parser.parse_args().check:
        validate(json.loads(REPORT.read_text()))
        print("Oxford metrics validated")
    else:
        os.environ["MLFLOW_ENABLE_TELEMETRY"] = "false"
        print("MLflow run", replay())
