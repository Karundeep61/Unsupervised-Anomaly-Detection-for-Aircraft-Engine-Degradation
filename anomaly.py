import torch
import numpy as np

def compute_anomaly_scores(model, windows, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.eval()
    model.to(device)

    with torch.no_grad():
        x = torch.from_numpy(windows).to(device)
        recon = model(x)

        scores = torch.mean((x - recon) ** 2, dim=(1, 2))

    return scores.cpu().numpy()