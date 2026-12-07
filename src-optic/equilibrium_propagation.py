"""Equilibrium Propagation: free phase, symmetric nudged phases (+beta, -beta), update."""
import torch


def copy_state(state):
    return [[tensor.clone() for tensor in group] for group in state]


class EquilibriumPropagation:
    def __init__(self, device, network, hamiltonian=None, **kwargs):
        self.device, self.network, self.hamiltonian = device, network, hamiltonian
        self.cost_function = hamiltonian.cost_function
        self.activation = hamiltonian.activation

    def evaluate(self, state, target=None, beta=0, details=False):
        """Energy of a state with the current parameters."""
        return self.hamiltonian.evaluate(state, self.network.param, target, beta, details)

    @torch.no_grad()
    def _energy_minimization(self, state, n_steps, epsilon, beta, target=None,
                             collect_energy=0, method="basic"):
        """n_steps of gradient descent on the energy; collect_energy selects recorded histories."""
        if collect_energy not in range(5):
            raise ValueError("collect_energy must be 0, 1, 2, 3 or 4")
        new_state = copy_state(state)
        gd_state = self.network._init_gd_state(epsilon, method, new_state)
        if collect_energy:
            energies, gradients, hist_states, energy_details = [], [], [copy_state(state)], []

        for _ in range(n_steps):
            force = self.hamiltonian.forward_inference(new_state, self.network.param, beta, target)
            new_state = self.network._update_state(gd_state, new_state, force)
            if collect_energy in {1, 3, 4}:
                hist_states.append(copy_state(new_state))
            if collect_energy in {2, 3}:
                energies.append(self.evaluate(new_state, target, beta))
            if collect_energy == 4:
                energy, parts = self.evaluate(new_state, target, beta, details=True)
                energies.append(energy)
                energy_details.append(parts)
                gradients.append(force)

        if collect_energy == 0:
            return new_state
        if collect_energy == 1:
            return new_state, hist_states
        if collect_energy == 2:
            return new_state, energies
        if collect_energy == 3:
            return new_state, hist_states, energies
        return new_state, energies, gradients, hist_states, energy_details

    def _symmetric_nudging(self, n_clamp, epsilon, beta, output_batch_data, state,
                           method, collect_energy=0):
        # Both nudged phases start from the free equilibrium.
        results = [self._energy_minimization(state, n_clamp, epsilon, b,
                                            output_batch_data, collect_energy, method)
                   for b in [beta, -beta]]
        if collect_energy:
            return [r[0] for r in results], [r[1] for r in results]
        return results

    @torch.no_grad()
    def full_training(self, dataloader, epochs, n_free, n_clamp, epsilon, beta,
                      eta_list, l2, verbose=2, method_inf="basic", method_lr="basic",
                      details=0, testing=False, **kwargs):
        """Train with EP. testing: optional test sets evaluated after every epoch.

        details=1 records free energies and parameters; 2 records free states and
        parameters; 3 also records nudged states and gradients.
        """
        if details not in range(4):
            raise ValueError("details must be 0, 1, 2 or 3")
        if beta == 0:
            raise ValueError("Training requires nonzero beta")
        costs = []

        def evaluate_tests(first=False):
            for test in testing:
                name = test.get("name", "Test")
                observed = self.full_inference(test["dataloader"], test["n_steps"],
                                               test["epsilon"], test.get("detailed_stat", False))
                if first:
                    test_results[name] = {key: [] for key in observed}
                for key, value in observed.items():
                    test_results[name][key].append(value)

        if testing is not False:
            test_results = {}
            evaluate_tests(first=True)
        optimizers = self.network._init_gd_param(method_lr, eta_list)
        if details:
            hist_param, hist_energies, hist_weights = [copy_state(self.network.param)], [], []
        if details > 1:
            hist_free, hist_positive, hist_negative = [], [], []
        if details > 2:
            hist_gradients, hist_weight_gradients = [], []

        for epoch in range(epochs):
            epoch_costs = []
            for inputs, targets in dataloader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                batch_size = inputs.size(0)
                state = self.network._initialization_neurons(inputs, batch_size)
                collect = [0, 2, 1, 3][details]
                relaxed = self._energy_minimization(state, n_free, epsilon, 0,
                                                    collect_energy=collect, method=method_inf)
                state = relaxed if details == 0 else relaxed[0]
                if details == 1:
                    hist_energies.append(relaxed[1])
                if details > 1:
                    hist_free.append(relaxed[1])
                if details == 3:
                    hist_energies.append(relaxed[2])
                    hist_weights.append(self.network._construct_weight_matrices())
                cost = self.cost_function.mean_cost(self.network._get_output(state), targets)

                phases = self._symmetric_nudging(n_clamp, epsilon, beta, targets, state,
                                                 method_inf, collect_energy=int(details > 2))
                if details > 2:
                    (positive, negative), histories = phases
                    hist_positive.append(histories[0])
                    hist_negative.append(histories[1])
                else:
                    positive, negative = phases
                gradients = self.hamiltonian._grad_param(
                    l2, batch_size, positive, negative, 1 / (2 * beta),
                    self.network.param)
                if details > 2:
                    hist_gradients.append(gradients)
                    hist_weight_gradients.append(self.network._specific_construct_weight_matrices(gradients))
                self.network._update_param(gradients, optimizers)
                if details:
                    hist_param.append(copy_state(self.network.param))
                epoch_costs.extend(cost.tolist())
            if testing is not False:
                evaluate_tests()
            costs.extend(epoch_costs)
            if verbose:
                print(f"Epoch {epoch + 1}/{epochs}: Average Cost = {sum(epoch_costs)/len(epoch_costs)}")

        result = {"costs": costs}
        if details:
            result["hist_param"] = hist_param
        if details in {1, 3}:
            result["hist_energies"] = hist_energies
        if details > 1:
            result.update(hist_states_pos=hist_positive, hist_states_neg=hist_negative,
                          hist_states_free=hist_free)
        if details > 2:
            result.update(hist_weights=hist_weights, hist_mgrad_weights=hist_weight_gradients)
            result["hist_mgrad [lambda, xi]"] = hist_gradients
        if testing is not False:
            result["test_results"] = test_results
        return result

    @torch.no_grad()
    def full_inference(self, dataloader, n_steps, epsilon, detailed_stat, method="basic"):
        results, targets = [], []
        for inputs, expected in dataloader:
            inputs, expected = inputs.to(self.device), expected.to(self.device)
            state = self.network._initialization_neurons(inputs, inputs.size(0))
            state = self._energy_minimization(state, n_steps, epsilon, 0, method=method)
            results.extend(torch.unbind(self.network._get_output(state), dim=0))
            targets.append(expected)
        return self.cost_function.evaluate_model(torch.stack(results),
                                                  torch.cat(targets).to(self.device), detailed_stat)
