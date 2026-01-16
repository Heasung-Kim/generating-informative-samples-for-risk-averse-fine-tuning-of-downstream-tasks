import sys
from pathlib import Path
import torch
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from models.task_models.polynomial_regressor import PolynomialRegressor

def main():
    # Instantiate a degree-2 polynomial regressor (weights/bias initialized to zero)
    model = PolynomialRegressor(degree=2)

    # Create a small batch of inputs: shape (batch, features).
    x = torch.tensor([[2.0, 1.0], [3.0, 1.0]], dtype=torch.float32)

    # Run forward
    out = model.forward(x)
    assert isinstance(out, dict), "forward should return a dict"
    sample = out["sample"]

    # sample should be (batch, 2) -> (x, yhat)
    assert sample.shape == (2, 2), f"unexpected sample shape: {sample.shape}"

    # Extract predicted yhat (second column)
    yhat = sample[:, 1:2]

    # Because weights and bias are zero-initialized, yhat must be all zeros
    assert torch.allclose(yhat, torch.zeros_like(yhat)), f"yhat not zero: {yhat}"

    # Check get_params returns zeros for weights and bias
    params = model.get_params()
    assert np.allclose(params["weights"], 0.0), f"weights not zero: {params['weights']}"
    assert np.allclose(params["bias"], 0.0), f"bias not zero: {params['bias']}"

    print("test_linear_regressor: PASS")


if __name__ == "__main__":
    main()
