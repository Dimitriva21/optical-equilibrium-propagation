"""Patterns xi, amplitudes lambda, neuron states and state quantization.

State = [active, supplementary], with active = [input, shared layers..., output].
Parameters = [xi, lambda], each a list with one tensor per interaction block.
"""
import math
import numpy as np
import torch
from gradient_descent import GradientDescentFactory


class OpticalNetRank:
    def __init__(self, batch_size, device, val_range=[0, 1],
                 init_states="non_zero", dtype="float32", rng_backend="torch",
                 lambda_denominator="total", lambda_std_scale=1., fixed_inputs=False,
                 pattern_limit=None, **kwargs):
        self.device = device
        self.dtype = getattr(torch, dtype)
        self.rng_backend = rng_backend
        self.lambda_denominator = lambda_denominator
        self.lambda_std_scale = lambda_std_scale
        self.fixed_inputs = fixed_inputs
        self.pattern_limit = pattern_limit
        self._initialize_parameters(kwargs["dim_active"], kwargs["dim_suphid"],
                                    kwargs["dim_rank"], kwargs["init_param"])
        self.batch_size = batch_size
        self.val_range = val_range
        self.init_states = self._select_init_states_method(init_states)
        method, self.precision = kwargs.get("quant_param", [None, 0])
        # "limit": clip states to +/- precision; "bit": clip and round to 2**precision levels.
        choices = {"bit": self.quantize_bit, "limit": self.quantize_limit, None: self.no_quantize}
        if method not in choices:
            raise ValueError(f"Unknown quantization method: {method}")
        self.quantize = choices[method]

    def _initialize_parameters(self, dim_active, dim_suphid, dim_rank, init_param):
        if len(dim_active) != len(dim_suphid) + 1 or len(dim_suphid) != len(dim_rank):
            raise ValueError("Each interaction block needs two active sets, one hidden set and one rank")
        self.dim_active, self.dim_suphid, self.dim_rank = dim_active, dim_suphid, dim_rank
        self.n_layers = len(dim_suphid)
        self.dim_phi = [dim_suphid[i] + dim_active[i] + dim_active[i + 1]
                        for i in range(self.n_layers)]
        # Initialization scale uses the number of dynamical units N_d (inputs excluded).
        self.dim_phi[0] = dim_active[1] + dim_suphid[0]
        self.init_param = init_param
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        if self.init_param == "paper_binary":
            self._init_rank_parameters_paper_binary()
        elif self.init_param == "paper_continuous":
            self._init_rank_parameters_paper_continuous()
        else:
            raise ValueError("Supported initializers: paper_binary, paper_continuous")

    def _init_rank_parameters_paper_binary(self):
        xi, lambda_k = [], []
        for i, (Nl, Kl, Na) in enumerate(zip(self.dim_phi, self.dim_rank, self.dim_active)):
            Nd = Nl + Na if i == 0 else Nl
            dynamic = self.dim_active[i+1] + self.dim_suphid[i]
            if self.rng_backend == "numpy":
                patterns = np.where(np.random.random((Kl, Nd)) < .5, -1., 1.)
                denominator = dynamic if self.lambda_denominator == "dynamic" else Nd
                amplitudes = np.random.randn(Kl) * math.sqrt(2 * Kl / denominator) * self.lambda_std_scale
                xi.append(torch.as_tensor(patterns, dtype=self.dtype, device=self.device))
                lambda_k.append(torch.as_tensor(amplitudes, dtype=self.dtype, device=self.device))
            else:
                rand_tensor = torch.full((Kl, Nd), 0.5, device=self.device)
                xi.append((torch.bernoulli(rand_tensor) * 2 - 1).to(self.dtype))
                amplitudes = (torch.randn(Kl, device=self.device) * (2.0 * Kl / Nd) ** 0.5).to(self.dtype)
                if self.lambda_denominator == "dynamic" or self.lambda_std_scale != 1.:
                    factor = math.sqrt(Nd / dynamic) if self.lambda_denominator == "dynamic" else 1.
                    amplitudes *= factor * self.lambda_std_scale
                lambda_k.append(amplitudes)
        self.param = [xi, lambda_k]

    def _init_rank_parameters_paper_continuous(self):
        xi, lambda_k = [], []
        for i, (Nl, Kl, Na) in enumerate(zip(self.dim_phi, self.dim_rank, self.dim_active)):
            Nd = Nl + Na if i == 0 else Nl
            xi.append(torch.rand(Kl, Nd, device=self.device) * 1.8 - 0.9)
            std_dev = (Kl / (0.03645 * Nl)) ** 0.5
            lambda_k.append(torch.randn(Kl, device=self.device) * std_dev)
        self.param = [xi, lambda_k]

    def _select_init_states_method(self, method):
        choices = {"non_zero": self._random_states_initialization,
                   "zero": self._zero_states_initialization}
        if method not in choices:
            raise ValueError("init_states must be non_zero or zero")
        return choices[method]

    def _random_states_initialization(self, batch_size, layer_size):
        return (torch.rand(batch_size, layer_size, dtype=self.dtype, device=self.device)
                * (self.val_range[1] - self.val_range[0]) + self.val_range[0])

    def _zero_states_initialization(self, batch_size, layer_size):
        return torch.zeros((batch_size, layer_size), dtype=self.dtype, device=self.device)

    def _initialization_neurons(self, input, batch_size=None, hidden_list=None,
                                output=None, suphid=None):
        if batch_size is None:
            batch_size = self.batch_size
        active = [input if input is not None else self.init_states(batch_size, self.dim_active[0])]
        active.extend(hidden_list if hidden_list is not None else
                      [self.init_states(batch_size, n) for n in self.dim_active[1:-1]])
        active.append(output if output is not None else self.init_states(batch_size, self.dim_active[-1]))
        supplementary = suphid if suphid is not None else [self.init_states(batch_size, n) for n in self.dim_suphid]
        return [active, supplementary]

    def _get_output(self, state):
        return state[0][-1].clone().detach()

    def _init_gd_state(self, epsilon, method, state):
        if isinstance(epsilon, float):
            epsilon = [epsilon] * self.n_layers
        active = GradientDescentFactory.create(method, self.n_layers + 1,
                                               [epsilon[0]] + epsilon, state[0])
        supplementary = GradientDescentFactory.create(method, self.n_layers, epsilon, state[1])
        return [active, supplementary]

    def quantize_single_tensor(self, tensor, levels, min_val=-1.571, max_val=1.571):
        clamped = torch.clamp(tensor, min_val, max_val)
        normalized = (clamped - min_val) / (max_val - min_val)
        quantized_levels = torch.round(normalized * (levels - 1))
        return min_val + (quantized_levels / (levels - 1)) * (max_val - min_val)

    def quantize_bit(self, tensor, min_val=-1.571, max_val=1.571):
        levels = 2 ** self.precision
        if isinstance(tensor, list):
            return [self.quantize_single_tensor(t, levels, min_val, max_val) for t in tensor]
        return self.quantize_single_tensor(tensor, levels, min_val, max_val)

    def quantize_limit(self, tensor):
        if self.precision is None or self.precision <= 0:
            return tensor
        if isinstance(tensor, list):
            return [torch.clamp(t, -self.precision, self.precision) for t in tensor]
        return torch.clamp(tensor, -self.precision, self.precision)

    def no_quantize(self, tensor):
        return tensor

    def _init_gd_param(self, method, lr_list):
        gd_lambda = GradientDescentFactory.create(method[1], self.n_layers, lr_list[1], self.param[1])
        gd_xi = GradientDescentFactory.create(method[0], self.n_layers, lr_list[0], self.param[0])
        return [gd_xi, gd_lambda]

    def _update_state(self, gd_state, state_nn, gradient):
        active = self.quantize(gd_state[0].update([t.clone() for t in state_nn[0]], gradient[0]))
        supplementary = self.quantize(gd_state[1].update([t.clone() for t in state_nn[1]], gradient[1]))
        if self.fixed_inputs:
            active[0] = state_nn[0][0].clone()
        return [active, supplementary]

    def _update_param(self, gradients, gradient_method):
        self.param[1] = gradient_method[1].update([t.clone() for t in self.param[1]], gradients[1])
        self.param[0] = gradient_method[0].update([t.clone() for t in self.param[0]], gradients[0])
        if self.pattern_limit is not None:
            self.param[0] = [p.clamp(-self.pattern_limit, self.pattern_limit) for p in self.param[0]]

    def _construct_weight_matrices(self):
        return [torch.einsum("k,ki,kj->ij", lam, xi, xi)
                for xi, lam in zip(self.param[0], self.param[1])]

    def _specific_construct_weight_matrices(self, mgrad):
        weights = []
        for i in range(self.n_layers):
            xi, lam = self.param[0][i], self.param[1][i]
            dx, dl = mgrad[0][i], mgrad[1][i]
            weights.append(torch.einsum("k,ki,kj->ij", dl, xi, xi)
                           + torch.einsum("k,ki,kj->ij", lam, dx, xi)
                           + torch.einsum("k,ki,kj->ij", lam, xi, dx))
        return weights
