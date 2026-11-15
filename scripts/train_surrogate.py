"""Training script for the Physics-Informed Battery Surrogate Model."""

import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import numpy as np
import pandas as pd

try:
    import torch
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    from src.models.pinn import BatteryPINN
    from src.models.loss import PhysicsInformedBatteryLoss
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


def train_pinn(
    data_csv_path: str,
    epochs: int = 30,
    batch_size: int = 16,
    lr: float = 0.002,
    seq_len: int = 60,
    output_dir: str = "checkpoints"
):
    if not TORCH_AVAILABLE:
        print("[!] PyTorch is not installed in the local environment.")
        print("    Run this training script on Kaggle using 'notebooks/01_kaggle_pipeline.ipynb'!")
        return

    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(data_csv_path)
    print(f"[*] Loaded training data: {len(df)} samples from {data_csv_path}")

    # Prepare features and targets
    features = df[["current_a", "voltage_v", "temp_surface_c"]].values
    soc_gt = df["soc"].values
    voltage_gt = df["voltage_v"].values
    t_surf_gt = df["temp_surface_c"].values
    curr_gt = df["current_a"].values

    # Construct sliding window sequences
    n_windows = len(features) - seq_len
    x_seqs = np.zeros((n_windows, seq_len, 3), dtype=np.float32)
    y_soc_seqs = np.zeros((n_windows, seq_len), dtype=np.float32)
    y_v_seqs = np.zeros((n_windows, seq_len), dtype=np.float32)
    y_curr_seqs = np.zeros((n_windows, seq_len), dtype=np.float32)
    y_tsurf_seqs = np.zeros((n_windows, seq_len), dtype=np.float32)

    for i in range(n_windows):
        x_seqs[i] = features[i:i + seq_len]
        y_soc_seqs[i] = soc_gt[i:i + seq_len]
        y_v_seqs[i] = voltage_gt[i:i + seq_len]
        y_curr_seqs[i] = curr_gt[i:i + seq_len]
        y_tsurf_seqs[i] = t_surf_gt[i:i + seq_len]

    dataset = TensorDataset(
        torch.tensor(x_seqs),
        torch.tensor(y_soc_seqs),
        torch.tensor(y_v_seqs),
        torch.tensor(y_curr_seqs),
        torch.tensor(y_tsurf_seqs)
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Training on device: {device}")

    model = BatteryPINN(input_dim=3, hidden_dim=64, num_layers=2, nominal_capacity_ah=5.0).to(device)
    criterion = PhysicsInformedBatteryLoss(nominal_capacity_ah=5.0)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        model.train()
        total_epoch_loss = 0.0
        v_epoch_loss = 0.0
        coulomb_epoch_loss = 0.0

        for batch_x, batch_soc, batch_v, batch_curr, batch_tsurf in dataloader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad()

            pred = model(batch_x)
            true_dict = {
                "voltage": batch_v.to(device),
                "current": batch_curr.to(device),
                "temp_surf": batch_tsurf.to(device),
                "soc_gt": batch_soc.to(device)
            }

            loss_dict = criterion(pred, true_dict)
            loss = loss_dict["total_loss"]
            loss.backward()
            optimizer.step()

            total_epoch_loss += loss.item()
            v_epoch_loss += loss_dict["loss_voltage"].item()
            coulomb_epoch_loss += loss_dict["loss_coulomb"].item()

        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch [{epoch:02d}/{epochs:02d}] - Loss: {total_epoch_loss/len(dataloader):.4f} | V_Loss: {v_epoch_loss/len(dataloader):.4f} | Coulomb_Loss: {coulomb_epoch_loss/len(dataloader):.4f}")

    checkpoint_path = os.path.join(output_dir, "pinn_surrogate_best.pt")
    torch.save(model.state_dict(), checkpoint_path)
    print(f"[+] Model checkpoint saved to: {checkpoint_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Physics-Informed Battery Surrogate Model")
    parser.add_argument("--data", type=str, default="data/processed/twin_wltp_simulation.csv", help="Path to simulation data CSV")
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.002, help="Learning rate")
    args = parser.parse_args()

    train_pinn(data_csv_path=args.data, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
