import torch
import torch.nn as nn
import torch.nn.functional as F


class PolynomialRegressor(nn.Module):
    def __init__(self, degree=1):
        """
        Polynomial Regressor: Takes x and predicts y, outputs (x, yhat)
        """
        super(PolynomialRegressor, self).__init__()
        self.degree = degree
        self.model = nn.Linear(degree, 1)  # Linear transformation for polynomial features
        self._initialize_weights()

    def _initialize_weights(self):
        """Initializes weights with zeros."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.zeros_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _polynomial_features(self, x):
        """Expands input x into polynomial features up to the specified degree."""
        x_expanded = torch.cat([x ** i for i in range(1, self.degree + 1)], dim=-1)
        return x_expanded

    def get_params(self):
        """Returns model parameters as a dictionary"""
        return {
            "weights": self.model.weight.data.clone().cpu().numpy(),
            "bias": self.model.bias.data.clone().cpu().numpy()
        }

    def forward(self, x):
        """Performs forward pass and outputs (x, yhat)."""
        x_input = x[:, 0].unsqueeze(-1)  # Extract only the first dimension of x
        x_poly = self._polynomial_features(x_input)  # Expand to polynomial features
        yhat = self.model(x_poly)  # Predict yhat
        x_y_hat_concat = torch.cat((x_input, yhat), dim=-1)  # Output (x, yhat)
        return {"sample": x_y_hat_concat, "aux_loss": 0.0}
