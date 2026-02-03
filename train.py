import torch
import torch.nn as nn 
from torch.utils.data import DataLoader, TensorDataset

def train_autoencoder(
        model, 
        train_windows,
        num_epochs = 50,
        batch_size = 64,
        learning_rate = 1e-3,
        device = None
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    model.train()

    dataset = TensorDataset(torch.from_numpy(train_windows))
    dataloader = DataLoader(
        dataset,
        batch_size = batch_size,
        shuffle = True,
        drop_last = False
    )

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr = learning_rate)

    for epoch in range(1, num_epochs + 1):
        epoch_loss = 0.0

        for (x_batch,) in dataloader:
            x_batch = x_batch.to(device)

            optimizer.zero_grad()

            recon = model(x_batch)
            loss = criterion(recon, x_batch)

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        epoch_loss /= len(dataloader)

        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch [{epoch}/{num_epochs}] - Loss: {epoch_loss:.6f}")

    return model

