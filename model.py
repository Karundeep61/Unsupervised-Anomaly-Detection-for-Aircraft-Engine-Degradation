import torch
import torch.nn as nn 

class MLPAutoencoder(nn.Module):
    def __init__(
            self,
            window_size: int,
            num_features: int,
            latent_dim: int = 16
    ):
        super().__init__()

        self.window_size = window_size
        self.num_features = num_features
        self.input_dim = window_size * num_features
        self.latent_dim = latent_dim

        self.encoder = nn.Sequential(
            nn.Linear(self.input_dim, 256),
            nn.ReLU(),

            nn.Linear(256, 64),
            nn.ReLU(),

            nn.Linear(64, latent_dim)
        )

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),

            nn.Linear(64, 256),
            nn.ReLU(),
            
            nn.Linear(256, self.input_dim)
        )

    def forward(self, x: torch.Tensor):

        batch_size = x.size(0)
        x_flat = x.view(batch_size, -1)
        z = self.encoder(x_flat)

        recon_flat = self.decoder(z)

        recon = recon_flat.view(
            batch_size,
            self.window_size,
            self.num_features
        )


        return recon