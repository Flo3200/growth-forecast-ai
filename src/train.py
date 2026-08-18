"""
Trainiert GrowthForecastNet auf dem Panel aus build_dataset.py und speichert das
Modell (state_dict) + Normalisierungs-Statistiken, sodass es später für eine
Wachstumsprognose eines einzelnen Landes wiederverwendet werden kann.
"""

import torch
import torch.nn as nn

from build_dataset import build_panel, split_and_normalize, FEATURE_COLUMNS, DATA_DIR
from model import GrowthForecastNet


def train(epochs=300, lr=1e-3, weight_decay=1e-4, model_out=None):
    model_out = model_out or (DATA_DIR / "growth_model.pt")
    df = build_panel()
    (Xtr, ytr), (Xval, yval), (Xtest, ytest), stats = split_and_normalize(df)

    Xtr, ytr = torch.tensor(Xtr), torch.tensor(ytr)
    Xval, yval = torch.tensor(Xval), torch.tensor(yval)
    Xtest, ytest = torch.tensor(Xtest), torch.tensor(ytest)

    model = GrowthForecastNet(n_features=len(FEATURE_COLUMNS))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    best_val = float("inf")
    best_state = None

    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        pred = model(Xtr)
        loss = loss_fn(pred, ytr)
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xval), yval).item()
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch % 20 == 0:
            print(f"epoch {epoch:4d}  train_mse={loss.item():.4f}  val_mse={val_loss:.4f}")

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_mse = loss_fn(model(Xtest), ytest).item()
    print(f"Bestes val_mse={best_val:.4f}  test_mse={test_mse:.4f}")

    torch.save({
        "state_dict": model.state_dict(),
        "n_features": len(FEATURE_COLUMNS),
        "feature_columns": FEATURE_COLUMNS,
        "norm_stats": stats,
    }, model_out)
    print(f"Modell gespeichert: {model_out}")
    return model, stats


if __name__ == "__main__":
    train()
