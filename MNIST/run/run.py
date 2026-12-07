"""Train MNIST from a configuration file in MNIST/config."""
import argparse
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src-optic"), str(Path(__file__).resolve().parent)]

from common import build_model, inference_arguments, new_output, seed, training_arguments
from results import ObservationWriter, summarize


def mnist_loaders(configuration, workspace, download=False):
    from data_loader import load_mnist
    data = configuration["data"]
    train, test = load_mnist(batch_size=data["batch_size"], shuffle=data["shuffle"],
                            normalize=data["normalize"], range_val=data["encoding"],
                            root=Path(workspace) / "data", download=download)
    if "test_shuffle" in data:
        from torch.utils.data import DataLoader
        test = DataLoader(test.dataset, batch_size=data["batch_size"], shuffle=data["test_shuffle"])
    return train, test


def test_inference(model, loader, configuration, run_seed):
    options = inference_arguments(configuration)
    offset = configuration["testing"].get("seed_offset")
    if offset is None:
        return model.full_inference(dataloader=loader, **options)
    import torch
    devices = [torch.cuda.current_device()] if model.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(run_seed + offset)
        return model.full_inference(dataloader=loader, **options)


def merge(defaults, overrides):
    result = copy.deepcopy(defaults)
    for key, value in overrides.items():
        result[key] = merge(result.get(key, {}), value) if isinstance(value, dict) else copy.deepcopy(value)
    return result


def load_jobs(path):
    settings = json.loads(Path(path).read_text(encoding="utf8"))
    return [
        {
            "source_id": job["source_id"],
            "study": settings["study"],
            "seed_policy": {"configuration_seed": settings["seed"],
                            "torch_numpy_seed": job.get("torch_numpy_seed")},
            "lifecycle": "reuse_model_reset_each_run" if settings["reuse_model"] else "fresh_model_each_run",
            "configurations": [merge(settings["defaults"], cfg) for cfg in job["configurations"]],
        }
        for job in settings["jobs"]
    ]


def run(plan, root, data_workspace, *, device="auto", output=None, download=False):
    """Run every configuration of one job, in order, from the job's seed."""
    configs = copy.deepcopy(plan["configurations"])
    selected_device = seed(plan, device)
    train_loader, test_loader = mnist_loaders(configs[0], data_workspace, download)
    train_eval_loader = None
    if plan["study"] == "parameter_budget":
        train_eval_cfg = copy.deepcopy(configs[0])
        train_eval_cfg["data"]["shuffle"] = False
        train_eval_loader, _ = mnist_loaders(train_eval_cfg, data_workspace, download)
    path = new_output(root, output, "mnist_" + plan["source_id"])
    writer = ObservationWriter(path, {**plan, "device": str(selected_device)})
    for cfg in configs:
        shared_model = build_model(cfg, selected_device) if plan["lifecycle"] == "reuse_model_reset_each_run" else None
        for index in range(cfg["run_count"]):
            print(f"{cfg['label']}: run {index+1}/{cfg['run_count']}", flush=True)
            model = shared_model if shared_model is not None else build_model(cfg, selected_device)
            if shared_model is not None:
                model.network.reset_parameters()
            testing = False
            if plan["study"] == "parameter_budget":
                # The Table S3 runs evaluated the test set after every epoch; kept so the random stream matches.
                tst = cfg["testing"]
                testing = [{"name": "Test", "dataloader": test_loader,
                            "n_steps": tst["n_steps"], "epsilon": tst["epsilon"], "detailed_stat": tst["detailed_stat"]}]
            model.full_training(dataloader=train_loader, testing=testing, **training_arguments(cfg))
            train_observations = None
            if plan["study"] == "precision":
                from measurements import measure_prediction_convergence
                steps, accuracy = measure_prediction_convergence(
                    model=model, test_loader=test_loader, max_steps=cfg["trajectory_steps"],
                    n_steps=cfg["testing"]["n_steps"], epsilon=cfg["testing"]["epsilon"],
                    method=cfg["testing"]["method"])
                test_observations = {"prediction_steps": float(steps), "accuracy": float(accuracy)}
            else:
                test_observations = test_inference(model, test_loader, cfg, plan["seed_policy"]["torch_numpy_seed"])
                if train_eval_loader is not None:
                    train_observations = model.full_inference(dataloader=train_eval_loader, **inference_arguments(cfg))
            writer.add(cfg, index, model, test_observations, train=train_observations)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--data", type=Path, default=ROOT / "outputs/datasets")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()

    jobs = load_jobs(args.config)
    if jobs[0]["study"] == "layered":
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
    output = new_output(ROOT, args.output, "mnist_" + args.config.stem)
    for job in jobs:
        run(job, ROOT, args.data, device=args.device,
            output=output / job["source_id"], download=args.download)
    summarize(output, jobs)
    print(output)


if __name__ == "__main__":
    main()
