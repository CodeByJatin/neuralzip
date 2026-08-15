import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from dataset_loader import get_dataloader
from model import ConvAutoencoder


class SSIMLoss(nn.Module):
    """Differentiable SSIM loss for perceptual quality optimization."""
    def __init__(self, window_size=11, channels=3):
        super(SSIMLoss, self).__init__()
        self.window_size = window_size
        self.channels = channels
        # Create a 1D Gaussian kernel
        sigma = 1.5
        coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
        gauss = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        gauss = gauss / gauss.sum()
        # Expand to 2D
        kernel_2d = gauss.unsqueeze(1) * gauss.unsqueeze(0)
        kernel_2d = kernel_2d.unsqueeze(0).unsqueeze(0)  # (1, 1, ws, ws)
        self.register_buffer('window', kernel_2d.expand(channels, 1, window_size, window_size))

    def forward(self, img1, img2):
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2
        pad = self.window_size // 2

        mu1 = F.conv2d(img1, self.window, padding=pad, groups=self.channels)
        mu2 = F.conv2d(img2, self.window, padding=pad, groups=self.channels)

        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(img1 * img1, self.window, padding=pad, groups=self.channels) - mu1_sq
        sigma2_sq = F.conv2d(img2 * img2, self.window, padding=pad, groups=self.channels) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, self.window, padding=pad, groups=self.channels) - mu1_mu2

        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
                   ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

        return 1.0 - ssim_map.mean()  # 1 - SSIM so we can minimize it


def main():
    data_dir = os.path.join('dataset', 'kodak')
    weights_path = 'weights.pth'
    epochs = 80

    device = torch.device("cpu")
    print("Using device: CPU")
    print("Model: ConvAutoencoder V2 (ResBlocks + SSIM Loss)")

    dataloader = get_dataloader(data_dir, batch_size=16, samples_per_epoch=2000)

    model = ConvAutoencoder().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    # Combined loss: MSE + L1 + SSIM
    mse_loss = nn.MSELoss()
    l1_loss = nn.L1Loss()
    ssim_loss = SSIMLoss().to(device)

    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5)

    print("Starting training...\n")

    best_loss = float('inf')

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        running_mse = 0.0
        running_l1 = 0.0
        running_ssim = 0.0

        for batch in dataloader:
            batch = batch.to(device)
            optimizer.zero_grad()

            outputs = model(batch)

            # Compute individual losses
            loss_mse = mse_loss(outputs, batch)
            loss_l1 = l1_loss(outputs, batch)
            loss_ssim = ssim_loss(outputs, batch)

            # Weighted combination
            loss = 0.3 * loss_mse + 0.3 * loss_l1 + 0.4 * loss_ssim

            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            running_mse += loss_mse.item()
            running_l1 += loss_l1.item()
            running_ssim += loss_ssim.item()

        n = len(dataloader)
        epoch_loss = running_loss / n
        epoch_mse = running_mse / n
        epoch_l1 = running_l1 / n
        epoch_ssim = running_ssim / n

        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch:02d}/{epochs} | Loss: {epoch_loss:.6f} | MSE: {epoch_mse:.6f} | L1: {epoch_l1:.5f} | SSIM: {epoch_ssim:.5f} | LR: {current_lr:.6f}")

        scheduler.step(epoch_loss)

        # Save best model
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(model.state_dict(), weights_path)

    print("\nTraining finished.")
    print(f"Best model saved to {weights_path}")

    file_size = os.path.getsize(weights_path)
    print(f"Weights file size: {file_size / 1024:.2f} KB")

    # Quick compression test
    model.eval()
    with torch.no_grad():
        sample = next(iter(dataloader))[0:1]
        z = model.compress(sample)
        original_elements = sample.numel()
        compressed_elements = z.numel()
        print(f"Compression ratio (elements): {original_elements / compressed_elements:.2f}x")


if __name__ == '__main__':
    main()
