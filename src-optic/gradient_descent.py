import torch


class GradientDescentBase:
    def __init__(self, n_dim, epsilon):
        self.n_dim = n_dim
        self.epsilon = epsilon


class BasicGradientDescent(GradientDescentBase):
    def update(self, states, gradients):
        for i in range(self.n_dim):
            states[i] += self.epsilon[i] * gradients[i]
        return states


class AdamGradientDescent(GradientDescentBase):
    def __init__(self, n_dim, epsilon, states, beta1=0.9, beta2=0.999, epsilon_hat=1e-8):
        super().__init__(n_dim, epsilon)
        self.beta1, self.beta2, self.epsilon_hat = beta1, beta2, epsilon_hat
        self.m = [torch.zeros_like(state) for state in states]
        self.v = [torch.zeros_like(state) for state in states]
        self.t = 0

    def update(self, states, gradients):
        self.t += 1
        for i in range(self.n_dim):
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * gradients[i]
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * gradients[i] ** 2
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)
            states[i] += self.epsilon[i] * m_hat / (torch.sqrt(v_hat) + self.epsilon_hat)
        return states


class BOPBinaryGradientDescent(GradientDescentBase):
    def __init__(self, n_dim, epsilon, states):
        super().__init__(n_dim, epsilon)
        self.momentum = [torch.zeros_like(state) for state in states]
        self.tau, self.gamma = epsilon["tau"], epsilon["gamma"]

    def update(self, states, gradients):
        for i in range(self.n_dim):
            self.momentum[i] = -self.gamma * gradients[i] + (1 - self.gamma) * self.momentum[i]
            flip = ((torch.abs(self.momentum[i]) > self.tau)
                    & (torch.sign(self.momentum[i]) == torch.sign(states[i])))
            states[i] = torch.where(flip, -states[i], states[i])
        return states


class NoneGradientDescent(GradientDescentBase):
    def update(self, states, gradients):
        return states


class GradientDescentFactory:
    @staticmethod
    def create(method, n_dim, epsilon, states, **kwargs):
        if method == "basic":
            return BasicGradientDescent(n_dim, epsilon)
        if method == "adam":
            return AdamGradientDescent(n_dim, epsilon, states, **kwargs)
        if method == "bop_binary":
            return BOPBinaryGradientDescent(n_dim, epsilon, states)
        if method == "none":
            return NoneGradientDescent(n_dim, epsilon)
        raise ValueError(f"Unknown optimizer: {method}")
