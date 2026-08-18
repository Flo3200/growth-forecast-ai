"""
Abruf von Wachstums-, Inflations- und Branchen-/Struktur-Daten über die World-Bank-API
(https://api.worldbank.org – kostenlos, ohne API-Key, gut für 150 Länder x mehrere Jahrzehnte).
"""

import time
import requests

WB_BASE = "https://api.worldbank.org/v2"

# Indikatoren, die die im Konzept geforderten Datenkategorien abdecken.
INDICATORS = {
    # Zielgröße / historisches Wachstum
    "gdp_growth": "NY.GDP.MKTP.KD.ZG",
    # Inflation
    "inflation": "FP.CPI.TOTL.ZG",
    # Struktur / bedeutendste Branchen (Wertschöpfungsanteile am BIP)
    "industry_share": "NV.IND.TOTL.ZS",
    "manufacturing_share": "NV.IND.MANF.ZS",
    "services_share": "NV.SRV.TOTL.ZS",
    "agriculture_share": "NV.AGR.TOTL.ZS",
    # weitere sinnvolle ökonomische Indikatoren
    "exports_share": "NE.EXP.GNFS.ZS",
    "investment_share": "NE.GDI.TOTL.ZS",
    "unemployment": "SL.UEM.TOTL.ZS",
    "government_debt": "GC.DOD.TOTL.GD.ZS",
    "fdi_inflow": "BX.KLT.DINV.WD.GD.ZS",
    "population_growth": "SP.POP.GROW",
}


def fetch_indicator(country_iso3: str, indicator_code: str, start_year=1990, end_year=2025):
    """Holt eine Zeitreihe für ein Land/einen Indikator. Gibt {jahr: wert} zurück."""
    url = f"{WB_BASE}/country/{country_iso3}/indicator/{indicator_code}"
    params = {"format": "json", "date": f"{start_year}:{end_year}", "per_page": 1000}
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    payload = resp.json()
    if len(payload) < 2 or payload[1] is None:
        return {}
    return {int(row["date"]): row["value"] for row in payload[1] if row["value"] is not None}


def fetch_all_indicators_for_country(country_iso3: str, pause=0.2):
    """Holt alle in INDICATORS definierten Reihen für ein Land."""
    series = {}
    for name, code in INDICATORS.items():
        series[name] = fetch_indicator(country_iso3, code)
        time.sleep(pause)  # freundlich zur API
    return series
