import torch
from tqdm import tqdm
from torch.utils.data import Dataset


class WeightedDataset(Dataset):
    def __init__(self, images, importance_weights, normalizing_constant):
        """
        Args:
            images (Tensor): A tensor of images with shape (N, C, H, W)
            values (Tensor): A tensor of values with shape (N,)
            normalizing_constant (float or int): A constant value
        """
        self.images = images
        self.importance_weights = importance_weights
        self.normalizing_constant = normalizing_constant

        self.weights = self.normalizing_constant / self.importance_weights
        self.weights = self.weights / (self.weights.mean() + 1e-12) # optional for stability
    
    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        weight = self.weights[idx] # p/q
        return image, weight

def get_average_loss(loss_function, dataloader, device="cuda:0"):
    losses = 0.0
    num_samples = 0

    with torch.no_grad():
        for images in tqdm(dataloader, desc="Evaluating"):
            if isinstance(images, (list, tuple)):
                images = images[0]
            images = images.to(device)

            loss = loss_function(images)
                
            losses += torch.sum(loss).item()
            num_samples += len(images)

    avg_loss = losses / num_samples
    print(f"Average loss: {avg_loss:.5f}")
    return avg_loss


from tqdm import tqdm
import matplotlib.pyplot as plt

def get_average_loss(loss_function, dataloader, device="cuda:0",
                     save_hist_path=None, hist_bins=50):
    """
    loss_function: images -> loss (tensor)
    dataloader: iterable of images (or (images, labels, ...) tuple)
    save_hist_path: path to save histogram image (e.g., 'loss_hist.png')
    hist_bins: number of histogram bins
    """
    total_loss_sum = 0.0
    total_count = 0
    all_losses = []   # loss values for histogram

    with torch.no_grad():
        for images in tqdm(dataloader, desc="Evaluating"):
            if isinstance(images, (list, tuple)):
                images = images[0]
            images = images.to(device)

            loss = loss_function(images)  # assume loss can have any shape

            # flatten loss to 1D and move to CPU
            loss_flat = loss.detach().view(-1).cpu()

            # for average loss calculation (average across all elements)
            total_loss_sum += loss_flat.sum().item()
            total_count += loss_flat.numel()

            # Store in list for histogram
            all_losses.append(loss_flat)

    # Total average loss
    avg_loss = total_loss_sum / total_count
    print(f"Average loss: {avg_loss:.5f}")

    # Save histogram
    if save_hist_path is not None and len(all_losses) > 0:
        all_losses_tensor = torch.cat(all_losses)  # Shape (N,)
        plt.figure()
        plt.hist(all_losses_tensor.numpy(), bins=hist_bins)#, range=[0.0, 0.006])
        plt.xlabel("Loss value")
        plt.ylabel("Count")
        plt.title("Loss histogram")
        plt.tight_layout()
        plt.savefig(save_hist_path)
        plt.close()
        print(f"Loss histogram saved to {save_hist_path}")

    return avg_loss

def get_weighted_dataset(dataloader, loss_function=None, normalizing_constant=None, device="cuda:0", loss_threshold=100.0):
    losses = 0.0
    num_samples = 0
    all_images = []
    all_losses = []

    # If loss_function is None, use a constant function
    if loss_function is None:
        loss_function = lambda x: 1e-12 * torch.ones(x.shape[0], device=device)
        normalizing_constant = 1e-12

    with torch.no_grad():
        for batch in dataloader:
            images = batch[0] if isinstance(batch, (list, tuple)) else batch
            images = images.to(device)

            loss = loss_function(images)  # Compute loss for each image
            
            # ---- Filter using threshold ----
            if loss_threshold is not None:
                mask = loss < loss_threshold      # e.g. loss_threshold = 0.006
                if mask.sum() == 0:               # Skip if no samples remain in this batch
                    continue
                images = images[mask]
                loss = loss[mask]
            # -----------------------------------
                
            losses += torch.sum(loss).item()
            num_samples += images.shape[0]

            all_images.append(images.cpu())  # Store images in CPU memory
            all_losses.append(loss.cpu())  # Store losses for importance weighting

    avg_loss = losses / num_samples
    #print(f"Average loss: {avg_loss:.5f}")

    # Stack all tensors
    all_images = torch.cat(all_images, dim=0)
    all_losses = torch.cat(all_losses, dim=0)
    normalizing_constant = torch.ones_like(all_losses).to(device) * normalizing_constant

    # Create weighted dataset
    weighted_dataset = WeightedDataset(all_images, all_losses.to(device), normalizing_constant.to(device))

    return weighted_dataset
