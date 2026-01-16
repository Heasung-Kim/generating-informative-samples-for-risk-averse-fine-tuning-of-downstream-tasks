"""
Part of this code is directly copied from the following repositories:

[1] Copyright (c) 2022 Guocheng Tan https://github.com/bot66/MNISTDiffusion under MIT License
"""

import os
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR


#torchvision ema implementation
#https://github.com/pytorch/vision/blob/main/references/classification/utils.py#L159
class ExponentialMovingAverage(torch.optim.swa_utils.AveragedModel):
    """Maintains moving averages of models parameters using an exponential decay.
    ``ema_avg = decay * avg_model_param + (1 - decay) * model_param``
    `torch.optim.swa_utils.AveragedModel <https://pytorch.org/docs/stable/optim.html#custom-averaging-strategies>`_
    is used to compute the EMA.
    """
    def __init__(self, model, decay, device="cpu"):
        def ema_avg(avg_model_param, model_param, num_averaged):
            return decay * avg_model_param + (1 - decay) * model_param
        super().__init__(model, device, ema_avg, use_buffers=True)
        

class DDPMTrainer:
    def __init__(self, learning_rate, batch_size, training_epoch, denoising_module, train_data_loader,
                 test_data_loader, timesteps, device, directory):
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.device = device
        self.training_epoch = training_epoch
        self.ckpt_path = os.path.join(directory, "ddpm.pt")

        # Load datasets
        self.train_dataloader = train_data_loader
        self.test_dataloader = test_data_loader

        # Initialize model
        self.model = denoising_module.to(self.device)

        self.model_ema_steps = 10
        self.model_ema_decay = 0.995

        self.log_freq = 10

        # Initialize Exponential Moving Average (EMA) for the model
        adjust = self.batch_size * self.model_ema_steps / self.training_epoch
        alpha = 1.0 - self.model_ema_decay
        alpha = min(1.0, alpha * adjust)
        self.model_ema = ExponentialMovingAverage(
            self.model, device=self.device, decay=1.0 - alpha
        )

        # Initialize optimizer and scheduler
        if list(self.model.parameters()):  # Check if model has trainable parameters
            self.optimizer = AdamW(self.model.parameters(), lr=self.learning_rate)
            self.scheduler = OneCycleLR(
                self.optimizer,
                max_lr=self.learning_rate,
                total_steps=self.training_epoch * len(self.train_dataloader),
                pct_start=0.25,
                anneal_strategy='cos'
            )
        else:
            self.optimizer = None  # No optimizer needed
            self.scheduler = None
            print("Warning: No trainable parameters found in the model. Skipping optimizer initialization.")

        # Loss function
        self.loss_fn = nn.MSELoss(reduction='mean')

        # Initialize global step counter
        self.global_steps = 0

    def load_model(self):
        if self.ckpt_path:
            self.load_checkpoint(self.ckpt_path)
            print("Load success from: ", self.ckpt_path)

    def load_checkpoint(self, checkpoint_path: str):
        """
        Load model and EMA weights from a checkpoint.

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

    def save_checkpoint(self, checkpoint_path: str):
        """
        Save model and EMA weights to a checkpoint.

        :param checkpoint_path: Path where the checkpoint will be saved.
        """
        ckpt = {
            "model": self.model.state_dict(),
            "model_ema": self.model_ema.state_dict()
        }
        torch.save(ckpt, checkpoint_path)
        print(f"Saved checkpoint to {checkpoint_path}.")

    def train_epoch(self, epoch: int):
        self.model.train()
        epoch_loss = 0.0

        for batch_idx, images in enumerate(self.train_dataloader):
            if isinstance(images, (list, tuple)):
                images = images[0]
            else:
                images = images
            images = images.to(self.device)

            # Forward pass
            noise = torch.randn_like(images).to(self.device)
            pred = self.model(images, noise)
            loss = self.loss_fn(pred, noise)

            # Backward pass and optimization
            loss.backward()
            self.optimizer.step()
            self.optimizer.zero_grad()
            self.scheduler.step()

            # Update EMA
            if self.global_steps % self.model_ema_steps == 0:
                self.model_ema.update_parameters(self.model)

            # Logging
            if self.global_steps % self.log_freq == 0:
                current_lr = self.scheduler.get_last_lr()[0]
                print(
                    f"Epoch [{epoch}/{self.training_epoch}], "
                    f"Step [{batch_idx + 1}/{len(self.train_dataloader)}], "
                    f"Loss: {loss.item():.5f}, LR: {current_lr:.6f}"
                )

            epoch_loss += loss.item()
            self.global_steps += 1

        avg_epoch_loss = epoch_loss / len(self.train_dataloader)
        print(f"Epoch [{epoch}/{self.training_epoch}] completed with average loss: {avg_epoch_loss:.5f}")

    def train(self):
        """
        Execute the training loop over the specified number of epochs.
        """
        training_epoch = self.training_epoch

        for epoch in range(1, training_epoch + 1):
            self.train_epoch(epoch)

            # Save checkpoint
            self.save_checkpoint(self.ckpt_path)
