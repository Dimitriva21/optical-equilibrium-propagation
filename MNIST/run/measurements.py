"""Table 1: test accuracy and number of steps for the prediction to stabilize."""
import numpy as np
import torch


@torch.no_grad()
def measure_prediction_convergence(model, test_loader, max_steps, n_steps, epsilon, method="basic"):
    """Run max_steps of free inference on the test set.

    Accuracy is read after n_steps. Prediction steps = last step at which the
    predicted class still differs from the prediction after max_steps.
    """
    assert n_steps <= max_steps
    steps, correct, total = [], 0, 0
    for inputs, targets in test_loader:
        inputs, targets = inputs.to(model.device), targets.to(model.device)
        state = model.network._initialization_neurons(input=inputs, batch_size=inputs.size(0))
        gd_state = model.network._init_gd_state(epsilon, method, state)
        history = []
        for step in range(max_steps):
            force = model.hamiltonian.forward_inference(state=state, param=model.network.param, beta=0, target=None)
            state = model.network._update_state(gd_state, state, force)
            output = model.network._get_output(state)
            history.append(torch.argmax(output, dim=1).cpu())
            if step == n_steps - 1:
                correct += (torch.argmax(output, dim=1) == torch.argmax(targets, dim=1)).sum().item()
                total += targets.size(0)
        history = torch.stack(history)
        for i in range(inputs.size(0)):
            changes = torch.where(history[:, i] != history[-1, i])[0]
            steps.append(0 if len(changes) == 0 else changes[-1].item() + 1)
    return np.mean(steps), correct / total
