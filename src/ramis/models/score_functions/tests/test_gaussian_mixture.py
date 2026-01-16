import sys
from pathlib import Path
import torch
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from models.score_functions.gaussian_mixture import GaussianMixtureDenoisingModel


if __name__ == "__main__":
    model = GaussianMixtureDenoisingModel(device='cuda')
    num_samples = 10000
    x_t = torch.randn(num_samples, 2, device=model.device)
    vis_steps = torch.linspace(0, model.num_steps - 1, 5, dtype=torch.int32, device=model.device)
    reverse_samples = []

    for step in range(model.num_steps - 1, -1, -1):
        t = torch.full((num_samples,), step, dtype=torch.int64, device=model.device)
        beta_t = model.betas[t].unsqueeze(-1)
        alpha_cumprod_t = model.alphas_cumprod[t].unsqueeze(-1)
        alpha_cumprod_t_1 = model.alphas_cumprod[t-1].unsqueeze(-1)
        sqrt_alpha_cumprod_t = model.sqrt_alphas_cumprod[t].unsqueeze(-1)
        sqrt_one_minus_alpha_cumprod_t = model.sqrt_one_minus_alphas_cumprod[t].unsqueeze(-1)
        alpha_t = model.alphas[t].unsqueeze(-1)

        pred_noise = model.forward(x_t, t)
        x_0_pred = torch.sqrt(1 / alpha_cumprod_t) * x_t - torch.sqrt(1 / alpha_cumprod_t - 1) * pred_noise
        x_0_pred = torch.clamp(x_0_pred, -1.0, 1.0)

        if step > 0:
            alpha_cumprod_t_prev = alpha_cumprod_t_1 #model.alphas_cumprod[t - 1]
            mean = (beta_t * torch.sqrt(alpha_cumprod_t_prev) / (1 - alpha_cumprod_t)) * x_0_pred + \
                   ((1 - alpha_cumprod_t_prev) * torch.sqrt(alpha_t) / (1 - alpha_cumprod_t)) * x_t
            std = torch.sqrt(beta_t * (1 - alpha_cumprod_t_prev) / (1 - alpha_cumprod_t))
        else:
            mean = (beta_t / (1 - alpha_cumprod_t)) * x_0_pred
            std = 0.0

        noise = torch.randn(num_samples, 2, device=model.device) * std if step > 0 else 0
        x_t = mean + noise

        if step in vis_steps:
            reverse_samples.append(x_t.clone().cpu())

    fig, axes = plt.subplots(1, 6, figsize=(18, 3))
    for i, ax in enumerate(axes[:-1]):
        x = reverse_samples[i][:, 0].numpy()
        y = reverse_samples[i][:, 1].numpy()

        xlim=(-1, 1)
        ylim=(-1, 1)
        ax.set_title(f"t = {model.num_steps - vis_steps[i]}")
        ax.hexbin(x, y, gridsize=50, cmap="plasma", bins='log',
                  extent=(xlim[0], xlim[1], ylim[0], ylim[1]))
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xticks([])
        ax.set_yticks([])
        

    axes[-1].scatter(x_t.cpu()[:, 0].numpy(), x_t.cpu()[:, 1].numpy(), alpha=0.5, s=10, color='red')
    axes[-1].set_xlim(-1, 1)
    axes[-1].set_ylim(-1, 1)
    axes[-1].set_title("Final Samples")
    plt.tight_layout()
    plt.savefig("results/gaussian_mixture_samples.png", dpi=150, bbox_inches='tight')
    plt.show()
