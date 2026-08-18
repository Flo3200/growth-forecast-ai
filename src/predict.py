"""
Nutzt das gespeicherte Modell (data/growth_model.pt), um für ein einzelnes Land die
Wachstumsprognose für das nächste Jahr zu berechnen. Holt dafür die aktuellsten
verfügbaren Werte live über die World-Bank-API.
"""

import sys
from pathlib import Path

import torch

from model import GrowthForecastNet
from worldbank import fetch_all_indicators_for_country, INDICATORS
from efw_loader import EFW_AREA_COLUMNS

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_model(path=None):
    path = path or (DATA_DIR / "growth_model.pt")
    ckpt = torch.load(path, map_location="cpu")
    model = GrowthForecastNet(n_features=ckpt["n_features"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["feature_columns"], ckpt["norm_stats"]


def latest_feature_vector(iso3, feature_columns, efw_latest_row=None):
    series = fetch_all_indicators_for_country(iso3)
    latest_common_year = min(max(v.keys()) for v in series.values() if v)

    values = {}
    for name in INDICATORS:
        values[name] = series[name].get(latest_common_year)
    for col in EFW_AREA_COLUMNS:
        values[col] = (efw_latest_row or {}).get(col)

    if any(values[c] is None for c in feature_columns):
        missing = [c for c in feature_columns if values.get(c) is None]
        raise ValueError(f"Fehlende Werte für {iso3} in Jahr {latest_common_year}: {missing}")

    return values, latest_common_year


def predict_growth(iso3, efw_latest_row=None, model_path=None):
    model, feature_columns, stats = load_model(model_path)
    values, year = latest_feature_vector(iso3, feature_columns, efw_latest_row)

    x = torch.tensor([[
        (values[c] - stats["mean"][c]) / stats["std"][c] for c in feature_columns
    ]], dtype=torch.float32)

    with torch.no_grad():
        pred_norm = model(x).item()

    pred = pred_norm * stats["target_std"] + stats["target_mean"]
    print(f"Prognose {iso3}: Basisjahr {year} -> Wachstum {year + 1}: {pred:.2f} %")
    return pred


if __name__ == "__main__":
    country = sys.argv[1] if len(sys.argv) > 1 else "DEU"
    predict_growth(country)
