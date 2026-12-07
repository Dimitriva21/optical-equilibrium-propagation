"""Quadratic output cost C = 1/2 sum (s_out - y)^2 and classification accuracy."""
import torch


class CostFunction:
    def __init__(self, device):
        self.device = device

    def mean_cost(self, output, target):
        return torch.mean(self.cost(output, target), dim=-1)

    def mean_cost_batch(self, output_batch, target_batch):
        return torch.mean(self.mean_cost(output_batch, target_batch))

    def evaluate_model(self, results, Y_data, detail=False):
        mean_cost = torch.mean(self.mean_cost(results, Y_data))
        predictions = torch.argmax(results, dim=1)
        true_classes = torch.argmax(Y_data, dim=1)
        if not detail:
            accuracy = (predictions == true_classes).sum() / len(Y_data)
            return {"mean_cost": mean_cost.cpu(), "accuracy": accuracy.cpu()}

        num_classes = results.shape[1]
        conf_matrix = torch.zeros(num_classes, num_classes, device=self.device)
        conf_matrix.index_add_(0, true_classes, torch.eye(num_classes, device=self.device)[predictions])
        accuracy = torch.diag(conf_matrix).sum() / conf_matrix.sum(dim=0).sum()
        return {"results": results.cpu(), "mean_cost": mean_cost.cpu(),
                "predictions": predictions.cpu(), "true_classes": true_classes.cpu(),
                "conf_matrix": conf_matrix.cpu(), "accuracy": accuracy.cpu()}


class QuadraticCost(CostFunction):
    def __init__(self, device, **kwargs):
        super().__init__(device)
        self.type = "QuadraticCost"

    def cost(self, output, target):
        return 0.5 * (output - target) ** 2

    def derivative(self, output, target):
        return output - target
