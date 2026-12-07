"""Write MNIST results: one NPZ per run, runs.csv and summary.csv (mean and SD over runs)."""
import csv
import json
from pathlib import Path


def json_value(value):
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy().tolist()
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


class ObservationWriter:
    def __init__(self, path, plan):
        self.path = Path(path)
        self.runs = []
        (self.path / "plan.json").write_text(json.dumps(json_value(plan), indent=2) + "\n", encoding="utf-8")

    def add(self, configuration, index, model, test, train=None):
        import numpy as np
        run_id = f"{configuration['experiment_id']}__r{index:02d}"
        arrays = {}
        for key in ("predictions", "true_classes"):
            if key in test:
                arrays[f"test__{key}"] = test[key].numpy()
        for group, parameters in zip(("xi", "lambda"), model.network.param):
            for layer, parameter in enumerate(parameters):
                arrays[f"parameter__{group}__{layer}"] = parameter.detach().cpu().numpy()
        np.savez_compressed(self.path / f"{run_id}.npz", **arrays)
        self.runs.append({"run_id": run_id, "experiment_id": configuration["experiment_id"],
                          "test_accuracy_fraction": float(test["accuracy"]),
                          "train_accuracy_fraction": float(train["accuracy"]) if train else "",
                          "prediction_steps": test.get("prediction_steps", ""),
                          "array_file": f"{run_id}.npz"})
        with (self.path / "runs.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(self.runs[0]))
            writer.writeheader()
            writer.writerows(self.runs)


def summarize(output, jobs):
    """Combine all jobs of a configuration file; SD is the population SD over runs (as in the paper)."""
    import pandas as pd
    labels = {cfg["experiment_id"]: cfg["label"] for job in jobs for cfg in job["configurations"]}
    rows = pd.concat([pd.read_csv(output / job["source_id"] / "runs.csv").assign(source_id=job["source_id"])
                      for job in jobs], ignore_index=True)
    rows["label"] = rows.experiment_id.map(labels)
    rows["array_file"] = rows.source_id + "/" + rows.array_file
    rows.to_csv(output / "runs.csv", index=False)
    groups = rows.groupby("label", sort=True)
    summary = groups.test_accuracy_fraction.agg(
        test_mean_percent=lambda v: 100 * v.mean(), test_SD_percent=lambda v: 100 * v.std(ddof=0), runs="size")
    if rows.train_accuracy_fraction.notna().any():
        summary["train_mean_percent"] = 100 * groups.train_accuracy_fraction.mean()
        summary["train_SD_percent"] = 100 * groups.train_accuracy_fraction.std(ddof=0)
    if rows.prediction_steps.notna().any():
        summary["prediction_steps_mean"] = groups.prediction_steps.mean()
        summary["prediction_steps_SD"] = groups.prediction_steps.std(ddof=0)
    summary.to_csv(output / "summary.csv")
