"""
Baut aus World-Bank-Daten (150 Länder) + EFW-Teilindizes ein Panel für das Training:

  Feature-Vektor x_t (Jahr t, alle Werte aus t, um Wachstum in t+1 vorherzusagen):
    [gdp_growth_t, inflation_t, industry_share_t, manufacturing_share_t, services_share_t,
     agriculture_share_t, exports_share_t, investment_share_t, unemployment_t,
     government_debt_t, fdi_inflow_t, population_growth_t,
     efw_area1_t, efw_area2_t, efw_area3_t, efw_area4_t, efw_area5_t]

  Zielgröße y_t = gdp_growth_{t+1}   (die tatsächliche 1-Jahres-Wachstumsrate im Folgejahr)

Zeitliche Aufteilung (kein Data Leakage): Train = alle Jahre bis 2017, Val = 2018-2020,
Test = 2021 bis zum letzten verfügbaren Jahr.
"""

import json
import numpy as np
import pandas as pd

from countries import COUNTRIES_150
from worldbank import fetch_all_indicators_for_country, INDICATORS
from efw_loader import load_efw, EFW_AREA_COLUMNS

FEATURE_COLUMNS = list(INDICATORS.keys()) + EFW_AREA_COLUMNS
TARGET_COLUMN = "gdp_growth_next"


def build_panel(efw_path="data/raw/efw.xlsx", out_path="data/panel.csv"):
    efw = load_efw(efw_path)

    rows = []
    for iso3 in COUNTRIES_150:
        series = fetch_all_indicators_for_country(iso3)
        years = sorted(series["gdp_growth"].keys())
        for year in years:
            row = {"iso3": iso3, "year": year}
            for name in INDICATORS:
                row[name] = series[name].get(year)
            rows.append(row)

    wb_df = pd.DataFrame(rows)
    merged = wb_df.merge(efw, on=["iso3", "year"], how="left")

    merged = merged.sort_values(["iso3", "year"])
    merged[TARGET_COLUMN] = merged.groupby("iso3")["gdp_growth"].shift(-1)

    merged = merged.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN])
    merged.to_csv(out_path, index=False)
    print(f"Panel gespeichert: {out_path} ({len(merged)} Zeilen, {merged['iso3'].nunique()} Länder)")
    return merged


def split_and_normalize(df, train_end=2017, val_end=2020, stats_path="data/norm_stats.json"):
    train = df[df["year"] <= train_end]
    val = df[(df["year"] > train_end) & (df["year"] <= val_end)]
    test = df[df["year"] > val_end]

    mean = train[FEATURE_COLUMNS].mean()
    std = train[FEATURE_COLUMNS].std().replace(0, 1.0)

    stats = {"mean": mean.to_dict(), "std": std.to_dict(),
             "target_mean": float(train[TARGET_COLUMN].mean()),
             "target_std": float(train[TARGET_COLUMN].std())}
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    def norm(part):
        X = ((part[FEATURE_COLUMNS] - mean) / std).values.astype(np.float32)
        y = ((part[TARGET_COLUMN] - stats["target_mean"]) / stats["target_std"]).values.astype(np.float32)
        return X, y

    return norm(train), norm(val), norm(test), stats


if __name__ == "__main__":
    df = build_panel()
    split_and_normalize(df)
