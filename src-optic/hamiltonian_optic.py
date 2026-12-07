"""Low-rank SPIM energy: J = (1/K) sum_k lambda_k xi_k xi_k^T for each interaction block.

implementation: "original" normalizes by 1/K (Wine, Table S3); "hybrid" by 1/(M*K),
with M the number of units in the block (other MNIST runs), i.e. lambda_hybrid = M * lambda.
type_diag: "No-mask" uses J, "No-diag" sets J_ii = 0, "Slower-diag" uses the
pi/4 finite-difference coupling (off-diagonal elements times sqrt(2), Supplementary Note 1).
exact_impl: exact parameter gradients of the masked energy instead of Eqs. (18)-(19).
"""
import torch


class HamiltonianOpticalRank:
    def __init__(self, device, dim_active, dim_suphid, dim_rank, cost_function,
                 activation, potential, type_diag="No-mask", exact_impl=False,
                 implementation="original", **kwargs):
        if implementation not in {"original", "hybrid"}:
            raise ValueError(f"Unknown Hamiltonian implementation: {implementation}")
        if type_diag not in {"No-mask", "No-diag", "Slower-diag"}:
            raise ValueError(f"Unknown interaction mode: {type_diag}")
        self.implementation = implementation
        self.normalization = "rank" if implementation == "original" else "block_rank"
        self.device = device
        self.n_layers = len(dim_suphid)
        prefactor = kwargs.get("layer_prefactor", 1.0)
        if isinstance(prefactor, (int, float)):
            self.layer_prefactor = [float(prefactor)] * self.n_layers
        elif isinstance(prefactor, (list, tuple)) and len(prefactor) == self.n_layers:
            self.layer_prefactor = list(prefactor)
        else:
            raise ValueError("layer_prefactor needs one number per interaction block")
        self.type_diag, self.exact_impl = type_diag, exact_impl
        self.dim_active, self.dim_suphid, self.dim_rank = dim_active, dim_suphid, dim_rank
        self.dim_phi = [dim_active[i] + dim_active[i+1] + dim_suphid[i]
                        for i in range(self.n_layers)]
        self.cost_function, self.activation, self.potential = cost_function, activation, potential
        # Each block contains its left active, right active and supplementary units.
        self._slices = [{"input": (dim_active[i], 0),
                         "output": (dim_active[i+1], dim_active[i]),
                         "suphid": (dim_suphid[i], self.dim_phi[i]-dim_suphid[i])}
                        for i in range(self.n_layers)]
        if implementation != "original":
            self.cached_masks = []
            for i, slices in enumerate(self._slices):
                masks = {name: self._generate_dynamics_mask(size, self.dim_phi[i], start)
                         for name, (size, start) in slices.items()}
                masks["energy"] = self._generate_energy_mask(self.dim_phi[i]) if exact_impl else None
                self.cached_masks.append(masks)


    def coupling(self, param, block=0):
        """Return the interaction matrix for one block."""
        xi, lam = param[0][block], param[1][block]
        matrix = (xi.T * lam) @ xi / self.dim_rank[block]
        if self.normalization == "block_rank":
            matrix = matrix / self.dim_phi[block]
        if self.type_diag == "Slower-diag":
            matrix = 2**.5 * matrix + (1 - 2**.5) * torch.diag(torch.diag(matrix))
        elif self.type_diag == "No-diag":
            matrix = matrix - torch.diag(torch.diag(matrix))
        return matrix

    def _use_original_grad_param(self):
        return (self.implementation == "original"
                or (self.implementation == "hybrid" and self.exact_impl
                    and self.type_diag in {"No-diag", "Slower-diag"}))

    def _scale(self, block, parameter=False):
        if self.implementation == "original":
            return 1.0 / self.dim_rank[block]
        return 1.0 / (self.dim_phi[block] * self.dim_rank[block])

    def _get_energy_mask(self, dim):
        """Coupling weights for the energy and exact parameter derivatives."""
        if self.type_diag == "No-mask":
            return torch.ones((dim, dim), device=self.device)
        mask = torch.ones((dim, dim), device=self.device)
        if self.type_diag == "Slower-diag":
            mask = mask * (2**0.5)
        diagonal = torch.arange(dim, device=self.device)
        mask[diagonal, diagonal] = 0.0 if self.type_diag == "No-diag" else 1.0
        return mask

    def mask(self, dim_i, dim_j, j_start):
        """Mask for the rows dim_i of a block, starting at column j_start."""
        if self.type_diag == "No-mask":
            return torch.ones(dim_i, dim_j, device=self.device)
        mask = torch.ones(dim_i, dim_j, device=self.device)
        j_end = j_start + dim_i
        if j_start < dim_j and j_end > 0:
            slice_start, slice_end = max(j_start, 0), min(j_end, dim_j)
            if slice_start < slice_end:
                i_start = max(0, -j_start)
                i_end = dim_i - max(0, j_end - dim_j)
                mask[i_start:i_end, slice_start:slice_end] -= torch.eye(
                    i_end-i_start, slice_end-slice_start, device=self.device)
        if self.type_diag == "Slower-diag":
            return torch.ones(dim_i, dim_j, device=self.device) + mask*(2**(1/2)) - mask
        return mask

    def _generate_energy_mask(self, dim):
        return None if self.type_diag == "No-mask" else self._get_energy_mask(dim)

    def _generate_dynamics_mask(self, dim_i, dim_j, j_start):
        return None if self.type_diag == "No-mask" else self.mask(dim_i, dim_j, j_start)

    def _compute_term(self, lambda_k, xi_out, xi_in, acti_phi, mask=None):
        if mask is None:
            projection = torch.matmul(acti_phi, xi_in.t())
            projection = projection * lambda_k
            return torch.matmul(projection, xi_out)
        return torch.einsum('k, ki, kj, ij, bj -> bi', lambda_k, xi_out, xi_in, mask, acti_phi)

    def _state_term(self, block, part, acti_phi, param):
        """Interaction field (without 1/K) on one group of neurons within a block."""
        size, start = self._slices[block][part]
        xi, lambda_k = param[0][block], param[1][block]
        xi_out = xi[:, -size:] if part == "suphid" else xi[:, start:start+size]
        if self.implementation == "original":
            mask = self.mask(size, self.dim_phi[block], start)
        else:
            mask = self.cached_masks[block][part]
        return self._compute_term(lambda_k, xi_out, xi, acti_phi, mask)

    @torch.no_grad()
    def evaluate(self, state, param, target, beta, details):
        """Energy of a batch of states (used only for recorded histories)."""
        interactions, potential = 0, 0
        active, suphid = state
        xi, lambda_k = param
        for i in range(self.n_layers):
            phi = torch.cat([active[i], active[i+1], suphid[i]], dim=1)
            acti_phi = self.activation.compute(phi)
            scale = self._scale(i)
            if self.implementation == "original":
                mask = (self._get_energy_mask(self.dim_phi[i]) if self.exact_impl
                        else torch.ones((self.dim_phi[i], self.dim_phi[i]), device=self.device))
            else:
                mask = self.cached_masks[i]["energy"]
            if mask is None:
                projection = torch.matmul(acti_phi, xi[i].t())
                term = torch.sum(lambda_k[i] * (projection ** 2), dim=1)
                interactions += 0.5 * scale * term
            else:
                interactions += 0.5 * scale * torch.einsum('k, ki, kj, bj, bi, ij -> b',
                    lambda_k[i], xi[i], xi[i], acti_phi, acti_phi, mask)
            potential += self.potential.compute(active[i+1]) + self.potential.compute(suphid[i])
        cost = (beta * self.cost_function.cost(output=active[-1], target=target).sum(dim=-1)
                if target is not None else torch.tensor([0], device=self.device))
        energy = potential + cost - interactions
        return (energy, [-interactions, potential, cost]) if details else energy

    @torch.no_grad()
    def forward_inference(self, state, param, beta, target=None, **kwargs):
        """Force -dE/ds on every dynamical unit (inputs stay fixed), Eq. (17)."""
        active, suphid = state
        phi = [torch.cat([active[i], active[i+1], suphid[i]], dim=1)
               for i in range(self.n_layers)]
        acti_phi = [self.activation.compute(s) for s in phi]
        deriv_active = [self.activation.derivative(s) for s in active]
        deriv_suphid = [self.activation.derivative(s) for s in suphid]
        active_grad = [torch.zeros_like(active[0])] + [None] * self.n_layers
        suphid_grad = [None] * self.n_layers
        for i in range(1, self.n_layers):
            term_prev = self._scale(i-1) * self._state_term(i-1, "output", acti_phi[i-1], param)
            term_curr = self._scale(i) * self._state_term(i, "input", acti_phi[i], param)
            active_grad[i] = (deriv_active[i] * self.layer_prefactor[i] * (term_prev + term_curr)
                              - self.potential.derivative(active[i]))
        term_out = self._scale(self.n_layers-1) * self._state_term(
            self.n_layers-1, "output", acti_phi[-1], param)
        if self.implementation == "original":
            active_grad[-1] = deriv_active[-1] * self.layer_prefactor[-1] * term_out - self.potential.derivative(active[-1])
        else:
            active_grad[-1] = self.layer_prefactor[-1] * deriv_active[-1] * term_out - self.potential.derivative(active[-1])
        for i in range(self.n_layers):
            term = self._state_term(i, "suphid", acti_phi[i], param)
            scale = self._scale(i)
            # Operation order kept identical to the paper runs (float32 rounding).
            if self.implementation == "original":
                interaction = deriv_suphid[i] * self.layer_prefactor[i] * scale * term
            elif i == self.n_layers-1:
                interaction = self.layer_prefactor[i] * deriv_suphid[i] * (scale * term)
            else:
                interaction = deriv_suphid[i] * self.layer_prefactor[i] * (scale * term)
            suphid_grad[i] = interaction - self.potential.derivative(suphid[i])
        if target is not None:
            active_grad[-1] -= beta * self.cost_function.derivative(output=active[-1], target=target)
        return [active_grad, suphid_grad]

    def _original_parameter_terms(self, phi, xi, lambda_k):
        """Parameter derivatives without 1/K: Eqs. (18)-(19), or the exact rule if exact_impl."""
        if not self.exact_impl:
            projection = torch.mm(phi, xi.t())
            lambda_term = (projection ** 2).sum(dim=0)
            xi_term = lambda_k.unsqueeze(1) * torch.mm(projection.t(), phi)
            return xi_term, lambda_term
        terms = torch.einsum('kj, bj -> bkj', xi, phi)
        summed = terms.sum(dim=-1)
        squared = (terms ** 2).sum(dim=-1)
        term_a = torch.einsum('bk, bm -> km', summed, phi)
        if self.type_diag == "No-mask":
            lambda_term = summed ** 2
            xi_term = torch.einsum('k, km -> km', lambda_k, term_a)
        else:
            term_b = xi * (phi ** 2).sum(dim=0)
            if self.type_diag == "No-diag":
                lambda_term = (summed ** 2) - squared
                xi_term = torch.einsum('k, km -> km', lambda_k, term_a-term_b)
            else:
                sqrt2 = 1.41421356
                lambda_term = sqrt2 * (summed ** 2) + (1.0-sqrt2) * squared
                combined = (sqrt2 * term_a) + (1.0-sqrt2) * term_b
                xi_term = torch.einsum('k, km -> km', lambda_k, combined)
        return xi_term, lambda_term.sum(dim=0)

    def _optimized_parameter_gradients(self, phi, xi, lambda_k, scale, mask):
        """Parameter derivatives including the normalization scale."""
        if mask is not None:
            xi_grad = -scale * torch.einsum('k, kj, bj, bm, jm -> km', lambda_k, xi, phi, phi, mask)
            lambda_grad = -0.5 * scale * torch.einsum('kj, km, bj, bm, jm -> k', xi, xi, phi, phi, mask)
        else:
            projection = torch.matmul(phi, xi.t())
            xi_grad = -scale * (torch.matmul(phi.t(), projection).t() * lambda_k.unsqueeze(1))
            lambda_grad = -0.5 * scale * (projection**2).sum(dim=0)
        return xi_grad, lambda_grad

    @torch.no_grad()
    def _grad_param(self, l2, actual_batch_size, state_pos, state_neg, B, param, **kwargs):
        """EP update direction, Eq. (3): B * (dE/dtheta(-beta) - dE/dtheta(+beta)) / batch - L2 term."""
        xi, lambda_k = param
        active_pos = [self.activation.compute(layer) for layer in state_pos[0]]
        active_neg = [self.activation.compute(layer) for layer in state_neg[0]]
        suphid_pos = [self.activation.compute(layer) for layer in state_pos[1]]
        suphid_neg = [self.activation.compute(layer) for layer in state_neg[1]]
        phi_pos = [torch.cat([active_pos[i], active_pos[i+1], suphid_pos[i]], dim=1) for i in range(self.n_layers)]
        phi_neg = [torch.cat([active_neg[i], active_neg[i+1], suphid_neg[i]], dim=1) for i in range(self.n_layers)]
        mgrad_xi, mgrad_lambda = [], []
        for i in range(self.n_layers):
            scale = self._scale(i, parameter=True)
            if self._use_original_grad_param():
                xi_pos, lam_pos = self._original_parameter_terms(phi_pos[i], xi[i], lambda_k[i])
                xi_neg, lam_neg = self._original_parameter_terms(phi_neg[i], xi[i], lambda_k[i])
                xi_grad_pos, xi_grad_neg = -scale * xi_pos, -scale * xi_neg
                lambda_grad_pos, lambda_grad_neg = -0.5 * scale * lam_pos, -0.5 * scale * lam_neg
            else:
                mask = self.cached_masks[i]["energy"]
                xi_grad_pos, lambda_grad_pos = self._optimized_parameter_gradients(phi_pos[i], xi[i], lambda_k[i], scale, mask)
                xi_grad_neg, lambda_grad_neg = self._optimized_parameter_gradients(phi_neg[i], xi[i], lambda_k[i], scale, mask)
            mgrad_xi.append(-((B / actual_batch_size) * (xi_grad_pos-xi_grad_neg) + l2[0] * xi[i]))
            mgrad_lambda.append(-((B / actual_batch_size) * (lambda_grad_pos-lambda_grad_neg) + l2[1] * lambda_k[i]))
        return [mgrad_xi, mgrad_lambda]
