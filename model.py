import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """A residual block that preserves fine details through skip connections."""
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )
        self.relu = nn.ReLU(True)

    def forward(self, x):
        residual = x
        out = self.block(x)
        out = out + residual  # Skip connection
        return self.relu(out)


class ConvAutoencoder(nn.Module):
    def __init__(self):
        super(ConvAutoencoder, self).__init__()

        # Encoder: (B, 3, H, W) -> (B, 16, H/8, W/8)
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1),    # -> (64, H/2, W/2)
            nn.ReLU(True),
            ResidualBlock(64),
            nn.Conv2d(64, 32, kernel_size=3, stride=2, padding=1),   # -> (32, H/4, W/4)
            nn.ReLU(True),
            ResidualBlock(32),
            nn.Conv2d(32, 16, kernel_size=3, stride=2, padding=1),   # -> (16, H/8, W/8)
            nn.Sigmoid()
        )

        # Decoder: (B, 16, H/8, W/8) -> (B, 3, H, W)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(16, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(True),
            ResidualBlock(32),
            nn.ConvTranspose2d(32, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(True),
            ResidualBlock(64),
            nn.ConvTranspose2d(64, 3, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid()
        )

    def compress(self, x):
        return self.encoder(x)

    def decompress(self, z):
        return self.decoder(z)

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)


if __name__ == '__main__':
    model = ConvAutoencoder()
    print("ConvAutoencoder V2 Architecture (with ResBlocks):")
    print(model)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nTotal parameters: {total_params:,}")

    # Test pass
    dummy_input = torch.randn(1, 3, 64, 64)
    compressed = model.compress(dummy_input)
    reconstructed = model.decompress(compressed)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Compressed shape: {compressed.shape}")
    print(f"Reconstructed shape: {reconstructed.shape}")
