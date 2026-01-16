"""
Part of this code is adopted from the following repositories:

[2] Copyright (c) 2021 Runtian Zhai, Chen Dan, J. Zico Kolter, Pradeep Ravikumar https://github.com/RuntianZ/doro under MIT License
"""

import os
import math
import torch
import torch.nn as nn
from torch.optim import AdamW, SGD, Adam
import numpy as np
import scipy.optimize as sopt
import torch.nn.functional as F


class TaskModelTrainer:
    """Task Model Trainer."""

    def __init__(self, learning_rate, batch_size, training_epoch, task_model, loss_function, dataset_name, objective,
                 train_data_loader, test_data_loader, device):
        """
        
        """
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.device = device
        self.training_epoch = training_epoch
        self.dataset_name = dataset_name
        self.objective = objective

        # Load datasets
        self.train_dataloader = train_data_loader
        self.test_dataloader = test_data_loader

        self.log_freq = 10

        # Initialize model
        self.model = task_model.to(self.device)
        self.alpha = nn.Parameter(torch.tensor(0.01, device=self.device)) # torch.tensor(0.01, device=self.device, requires_grad=True)
        self.optimizer = AdamW(list(self.model.parameters()) + [self.alpha], lr=self.learning_rate)
        self.loss_fn = loss_function

        # Initialize global step counter
        self.global_steps = 0

    def set_alpha(self, value):
        with torch.no_grad():
           self.alpha.copy_(torch.as_tensor(value, device=self.alpha.device, dtype=self.alpha.dtype))
        self.optimizer = AdamW(list(self.model.parameters()) + [self.alpha], lr=self.learning_rate)

    
    def load_model(self, model_path=None):
        if model_path is not None:
            self.load_checkpoint(model_path)
            # print("Load success from: ", base_model_path)
        else:
            raise FileNotFoundError

    def load_checkpoint(self, checkpoint_path: str):
        """
        Load model weights from a checkpoint.

        :param checkpoint_path: Path to the checkpoint file.
        """
        if os.path.exists(checkpoint_path):
            ckpt = torch.load(checkpoint_path, map_location=self.device)
            if "model_ema" in ckpt:
                self.model_ema.load_state_dict(ckpt["model_ema"])
            if "model" in ckpt:
                self.model.load_state_dict(ckpt["model"])
            print(f"Loaded checkpoint from {checkpoint_path}.")
        else:
            print(f"Checkpoint not found at {checkpoint_path}.")
            raise FileNotFoundError

    def save_checkpoint(self, checkpoint_path: str):
        """
        Save model weights to a checkpoint.

        :param checkpoint_path: Path where the checkpoint will be saved.
        """
        ckpt = {
            "model": self.model.state_dict()
        }
        torch.save(ckpt, checkpoint_path)
        print(f"Saved checkpoint to {checkpoint_path}.")

    def erm(self, importance_train_dataloader, validation_dataloader, epochs, learning_rate, beta, model_path):
        self.learning_rate = learning_rate
        best_val_loss = float('inf')  # Track best validation loss

        for epoch in range(1, epochs + 1):
            self.model.train()
            epoch_loss = 0.0

            for batch_idx, batch_triplet in enumerate(importance_train_dataloader):
                images, _ = batch_triplet[0].to(self.device), batch_triplet[1].to(self.device)

                # Forward pass
                output = self.model(images)
                mse_loss = self.loss_fn(output["sample"], images)  # .mean(dim=1)#[1, 2, 3])
                loss = mse_loss.mean() + output["aux_loss"]

                # Backward pass and optimization
                loss.backward()
                self.optimizer.step()
                self.optimizer.zero_grad()

                # Logging
                if self.global_steps % self.log_freq == 0:
                    current_lr = self.optimizer.param_groups[0]['lr']
                    print(f"Epoch [{epoch}/{epochs}], "
                          f"Step [{batch_idx + 1}/{len(importance_train_dataloader)}], "
                          f"Loss: {loss.item():.5f}, LR: {current_lr:.6f}")

                epoch_loss += loss.item()
                self.global_steps += 1

            avg_epoch_loss = epoch_loss / len(importance_train_dataloader)
            print(f"Epoch [{epoch}/{epochs}] completed with average loss: {avg_epoch_loss:.5f}")

            # Validate model
            val_loss = self.validate_one_epoch(0.0, validation_dataloader)
            print(f"Validation Loss after Epoch [{epoch}]: {val_loss:.5f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                print(f"New best model saved at {model_path} with validation loss: {best_val_loss:.5f}")
                self.save_checkpoint(model_path)

        print(f"Training complete. Best model saved at {model_path} with validation loss: {best_val_loss:.5f}")

    def cvar(self, importance_train_dataloader, validation_dataloader, epochs, learning_rate, beta, model_path):
        self.learning_rate = learning_rate
        best_val_loss = float('inf')

        for epoch in range(1, epochs + 1):
            self.model.train()
            epoch_loss = 0.0

            for batch_idx, batch_triplet in enumerate(importance_train_dataloader):
                images, weights = batch_triplet[0].to(self.device), batch_triplet[1].to(self.device)

                # Forward pass
                output = self.model(images)
                mse_loss = self.loss_fn(output["sample"], images)
                loss = mse_loss.mean(dim=list(range(1, mse_loss.ndim))) + output["aux_loss"]
                
                # Normalize importance weights

                # Option 1: strict relu
                relu_term = F.relu(loss - self.alpha)  # [B]

                # Option 2: Smoothed hinge
                # epsilon = 1.0 #  
                # weights = weights + epsilon
                # w_sum = weights.sum()
                # weights = weights / (w_sum + 1e-12)
                # tau = 0.1
                # delta = (loss - self.alpha) / tau      # [B]
                # relu_term = tau * F.softplus(delta) # [B]
                
                cvar_loss = self.alpha + (1.0 / (1.0 - beta)) * torch.mean(weights * relu_term)

                # Backward pass and optimization
                cvar_loss.backward()
                self.optimizer.step()
                self.optimizer.zero_grad()
                
                # Logging
                if self.global_steps % self.log_freq == 0:
                    current_lr = self.optimizer.param_groups[0]['lr']
                    print(f"Epoch [{epoch}/{epochs}], "
                          f"Step [{batch_idx + 1}/{len(importance_train_dataloader)}], "
                          f"Loss: {cvar_loss.item():.5f}, LR: {current_lr:.6f}, "
                          f"Alpha: {self.alpha.item():.5f}")

                epoch_loss += cvar_loss.item()
                self.global_steps += 1

            avg_epoch_loss = epoch_loss / len(importance_train_dataloader)
            if epoch%100==0 : print(f"Epoch [{epoch}/{epochs}] completed with average loss: {avg_epoch_loss:.5f}")

            # Validate model
            val_loss = self.validate_one_epoch(beta, validation_dataloader)
            if epoch%100==0 :  print(f"Validation Loss after Epoch [{epoch}]: {val_loss:.5f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_checkpoint(model_path)
                if epoch%100==0 :
                    print(f"New best model saved at {model_path} with validation loss: {best_val_loss:.5f}")

        print(f"Training complete. Best model saved at {model_path} with validation loss: {best_val_loss:.5f}, alpha: {self.alpha.item():.5f}")

    def cvar_doro(self, train_dataloader, validation_dataloader, epochs, learning_rate, beta, model_path):
        model = self.model
        alpha = 1 - beta
        eps = 0.0 # 0.01
        best_val_loss = float('inf')  # Track best validation loss

        for epoch in range(1, epochs + 1):
            model.train()
            gamma = eps + alpha * (1 - eps)
            for batch_idx, batch_triplet in enumerate(train_dataloader):
                images, weights = batch_triplet[0].to(self.device), batch_triplet[1].to(self.device)

                # Forward pass
                output = self.model(images)
                mse_loss = self.loss_fn(output["sample"], images)
                loss = mse_loss.mean(dim=tuple(range(1, mse_loss.ndim))) + output["aux_loss"]

                batch_size = len(images)
                n1 = int(gamma * batch_size)
                n2 = int(eps * batch_size)
                rk = torch.argsort(loss, descending=True)
                loss = loss[rk[n2:n1]].sum() / alpha / (batch_size - n2)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

            # Validate model
            val_loss = self.validate_one_epoch(beta, validation_dataloader)
            if epoch%100==0 :  print(f"Validation Loss after Epoch [{epoch}]: {val_loss:.5f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_checkpoint(model_path)
                if epoch%100==0 :
                    print(f"New best model saved at {model_path} with validation loss: {best_val_loss:.5f}")

        print(f"Training complete. Best model saved at {model_path} with validation loss: {best_val_loss:.5f}")

    def chisq(self, train_dataloader, validation_dataloader, epochs, learning_rate, beta, model_path):
        model = self.model
        alpha = 1 - beta
        max_l = 10.
        C = math.sqrt(1 + (1 / alpha - 1) ** 2)

        best_val_loss = float('inf')  # Track best validation loss

        for epoch in range(1, epochs + 1):
            model.train()
            for batch_idx, batch_triplet in enumerate(train_dataloader):
                images, weights = batch_triplet[0].to(self.device), batch_triplet[1].to(self.device)

                # Forward pass
                output = self.model(images)
                mse_loss = self.loss_fn(output["sample"], images)  # .mean(dim=1)#[1, 2, 3])
                loss = mse_loss.mean(dim=list(range(1, mse_loss.ndim))) + output["aux_loss"]

                foo = lambda eta: C * math.sqrt((F.relu(loss - eta) ** 2).mean().item()) + eta
                opt_eta = sopt.brent(foo, brack=(0, max_l))
                loss = C * torch.sqrt((F.relu(loss - opt_eta) ** 2).mean()) + opt_eta

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

            # Validate model
            val_loss = self.validate_one_epoch(beta, validation_dataloader)
            if epoch%100==0 :  print(f"Validation Loss after Epoch [{epoch}]: {val_loss:.5f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_checkpoint(model_path)
                if epoch%100==0 :
                    print(f"New best model saved at {model_path} with validation loss: {best_val_loss:.5f}")

        print(f"Training complete. Best model saved at {model_path} with validation loss: {best_val_loss:.5f}")


    def validate_one_epoch_base_distribution(self, beta, validation_dataloader):
        self.model.eval()
        val_loss = 0.0

        loss_values = []
        with torch.no_grad():
            for batch_triplet in validation_dataloader:
                images, weights = batch_triplet[0].to(self.device), batch_triplet[1].to(self.device)
                output = self.model(images)
                loss = self.loss_fn(output["sample"], images)
                loss = loss.mean(dim=list(range(1, loss.ndim))) + output["aux_loss"]
                loss_values.append(loss.detach().cpu())

        loss_values = torch.cat(loss_values, dim=0).view(-1)

        # Number of worst samples to average: ceil((1-beta) * N)
        num_high_loss_beta = max(1, int(math.ceil((1.0 - beta) * float(loss_values.numel()))))

        # Sort descending and take top-k (worst losses)
        sorted_losses, _ = torch.sort(loss_values, descending=True)
        worst_k = sorted_losses[:num_high_loss_beta]

        val_loss = float(worst_k.mean().item())
        return val_loss


    def validate_one_epoch(self, beta, validation_dataloader):
        self.model.eval()

        losses_list, weights_list = [], []
        with torch.no_grad():
            for images, weights in validation_dataloader:
                images = images.to(self.device)
                weights = weights.to(self.device)

                out = self.model(images)
                loss = self.loss_fn(out["sample"], images)
                loss = loss.mean(dim=list(range(1, loss.ndim)))  # [B]

                losses_list.append(loss.detach().cpu().view(-1))
                weights_list.append(weights.detach().cpu().view(-1))

        losses = torch.cat(losses_list,  dim=0).to(torch.float64)   # [N]
        w      = torch.cat(weights_list, dim=0).to(torch.float64)   # [N], p/q
        N      = losses.numel()
        assert 0.0 <= beta < 1.0 and N > 0

        # normalize importance weights
        w = torch.clamp(w, min=0)
        w_sum = w.sum()
        assert torch.isfinite(w_sum) and w_sum > 0
        w /= w_sum

        # sort ascending by loss
        idx = torch.argsort(losses, descending=False)
        l_sorted = losses[idx]
        w_sorted = w[idx]
        cdf = torch.cumsum(w_sorted, dim=0)

        # weighted cutoff (right=True), but guarantee at least ceil((1-beta)*N) tail count
        q_idx = int(torch.searchsorted(cdf, torch.tensor(float(beta)), right=True))
        min_tail = max(1, int(math.ceil((1.0 - beta) * float(N))))
        q_idx = min(q_idx, N - min_tail)   # ensure tail has >= min_tail elements

        tail_w = w_sorted[q_idx:]
        tail_l = l_sorted[q_idx:]
        cvar = (tail_w * tail_l).sum() / tail_w.sum()
        return float(cvar.item())


    def train(self, algorithm_name, train_dataloader, validation_dataloader, epochs, learning_rate, beta, model_path):
        
        self.optimizer.param_groups[0]["lr"] = learning_rate
        
        if algorithm_name == 'erm':
            self.erm(train_dataloader, validation_dataloader, epochs, learning_rate, beta, model_path)
        elif algorithm_name == 'is_cvar' or algorithm_name == 'cvar':
            self.cvar(train_dataloader, validation_dataloader, epochs, learning_rate, beta, model_path)
        elif algorithm_name == 'cvar_doro':
            self.cvar_doro(train_dataloader, validation_dataloader, epochs, learning_rate, beta, model_path)
        elif algorithm_name == 'chisq':
            self.chisq(train_dataloader, validation_dataloader, epochs, learning_rate, beta, model_path)
        else:
            raise NotImplementedError

    def test(self, dataloader, test_results_path):
        self.model.eval()
        inputs = []
        losses = []

        with torch.no_grad():
            for batch_idx, images in enumerate(dataloader):
                if isinstance(images, (list, tuple)):
                    images = images[0]
                    
                images = images.to(self.device)
                inputs.append(images)

                # Forward pass
                output = self.model(images)
                # pred.append(output)
                loss = self.loss_fn(output["sample"], images)
                loss = loss.mean(dim=tuple(range(1, loss.ndim)))
                losses.append(loss)

        inputs = torch.concatenate(inputs, dim=0)
        losses = torch.concatenate(losses, dim=0)

        np.save(test_results_path, losses.detach().cpu().numpy())
        print(f"loss info saved to {test_results_path}")

        avg_loss = losses.mean().item()
        print(f"Test Average Loss (mean over all samples): {avg_loss:.5f}")

        # ===== CVaR worst-tail stats =====
        losses_np = losses.detach().cpu().numpy().reshape(-1)
        sorted_losses = np.sort(losses_np)   # ascending
        N = sorted_losses.size

        tail_percents = [99, 95, 90, 80, 50, 100]

        print("=========== CVaR worst-tail stats ===========")
        for p in tail_percents:
            tail_frac = (100 - p) / 100.0     # p=99, then tail_frac=0.01 (worst 1%)
            if p == 100:
                k = N
                worst_k = sorted_losses
            else:
                k = max(1, int(np.ceil(tail_frac * N)))
                worst_k = sorted_losses[-k:]  # worst k

            cvar = worst_k.mean()
            print(
                f"beta~{p:3d}  -> worst {k}/{N} samples "
                f"(top {tail_frac*100:5.1f}% losses) mean: {cvar:.6f}"
            )
        print("===================================================")

        return inputs, losses