"""Shared model construction, seeds and run settings."""
from __future__ import annotations

import copy
from pathlib import Path


def seed(plan, device="auto"):
    import random
    import numpy as np
    import torch
    policy = plan["seed_policy"]
    initial = policy["configuration_seed"]
    selected = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else torch.device(device)
    torch.manual_seed(initial)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(initial)
    random.seed(initial)
    np.random.seed(initial)
    if policy.get("torch_numpy_seed") is not None:
        torch.manual_seed(policy["torch_numpy_seed"])
        np.random.seed(policy["torch_numpy_seed"])
    return selected


def build_model(configuration, device):
    from activation import SinActivation
    from cost_function import QuadraticCost
    from equilibrium_propagation import EquilibriumPropagation
    from hamiltonian_optic import HamiltonianOpticalRank
    from network_optic import OpticalNetRank
    from potential import OriginalPotential
    arch, ham = configuration["architecture"], configuration["hamiltonian"]
    return EquilibriumPropagation(
        device=device,
        network=OpticalNetRank(device=device, batch_size=configuration["data"]["batch_size"],
                              val_range=configuration["data"]["encoding"], **copy.deepcopy(arch)),
        hamiltonian=HamiltonianOpticalRank(
            device=device, dim_active=arch["dim_active"], dim_suphid=arch["dim_suphid"],
            dim_rank=arch["dim_rank"], cost_function=QuadraticCost(device),
            activation=SinActivation(ham.get("activation_limit")),
            potential=OriginalPotential(k=ham["potential_k"], constant=ham["potential_constant"],
                                        phase=ham["potential_phase"]),
            type_diag=ham["type_diag"], exact_impl=ham["exact_impl"],
            layer_prefactor=ham.get("layer_prefactor", 1.0),
            implementation=configuration["implementation"]))


def training_arguments(configuration):
    trn = configuration["training"]
    return {key: copy.deepcopy(trn[key]) for key in (
        "epochs", "n_free", "n_clamp", "epsilon", "beta", "eta_list", "l2", "verbose", "method_inf", "method_lr")}


def inference_arguments(configuration):
    cfg = configuration["testing"]
    return {"n_steps": cfg["n_steps"], "epsilon": cfg["epsilon"],
            "detailed_stat": cfg["detailed_stat"], "method": cfg["method"]}


def new_output(root, requested, prefix):
    from datetime import datetime, timezone
    import uuid
    root = Path(root).resolve()
    path = Path(requested).resolve() if requested else root / "outputs" / f"{prefix}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:6]}"
    for protected in ("MNIST/data", "MNIST/config", "Wine/data", "src-optic"):
        if path.is_relative_to(root / protected):
            raise ValueError(f"Choose an output folder outside {protected}")
    path.mkdir(parents=True, exist_ok=False)
    return path
