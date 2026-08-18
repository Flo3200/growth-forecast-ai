"""
Lädt die Teilindizes des Economic Freedom of the World (EFW) Index des Fraser Institute.

WICHTIG (getestet): Die Fraser-Institute-Website blockiert automatisierte Zugriffe
(HTTP 403 bei direktem Abruf, auch aus Colab). Es gibt keine öffentliche Live-API dafür.

Deshalb zwei Wege, absteigend nach Komfort:

1. own_mirror (empfohlen für Colab): Die Exceldatei einmalig manuell herunterladen
   (https://www.fraserinstitute.org/economic-freedom/dataset -> "Economic Freedom of
   the World <Jahr> Annual Report" Excel-Datei), in data/raw/efw.xlsx ablegen bzw. bei
   Nutzung in Colab über Google Drive einbinden oder direkt ins Repo committen
   (data/raw/efw.xlsx, Datei ist klein, < 5 MB).

2. Alternative Quelle: Heritage Foundation "Index of Economic Freedom" bietet einen
   CSV-Export unter https://www.heritage.org/index/explore -> Download. Hat andere,
   aber ebenfalls vollständige Teilindizes (12 Komponenten in 4 Kategorien).

Diese Datei enthält den Parser für das Fraser-Excel-Format. Die 5 Hauptbereiche und
alle Sub-Komponenten werden als eigene Feature-Spalten (efw_area1 ... efw_area5,
efw_1a, efw_1b, ...) übernommen.
"""

import pandas as pd

EFW_AREA_COLUMNS = [f"efw_area{i}" for i in range(1, 6)]


def load_efw(path="data/raw/efw.xlsx", sheet_name="EFW Data"):
    """
    Erwartet die offizielle Fraser-Institute-Exceldatei ("Data for Researchers" o.ä. Tab).
    Gibt ein DataFrame mit Spalten [iso3, year, efw_area1..5, efw_summary, efw_<component>...] zurück.

    Da sich das genaue Excel-Layout von Jahr zu Jahr leicht ändert, hier ein robuster,
    spaltennamen-basierter Ansatz statt fixer Spaltenindizes.
    """
    raw = pd.read_excel(path, sheet_name=sheet_name)
    raw.columns = [str(c).strip() for c in raw.columns]

    rename_map = {}
    for c in raw.columns:
        cl = c.lower()
        if cl in ("iso_code", "iso code", "iso3", "iso_code_3"):
            rename_map[c] = "iso3"
        elif cl == "year":
            rename_map[c] = "year"
        elif "summary" in cl and "rating" in cl:
            rename_map[c] = "efw_summary"
        elif cl.startswith("area"):
            # z.B. "Area 1: Size of Government" -> efw_area1
            num = "".join(ch for ch in cl.split(":")[0] if ch.isdigit())
            if num:
                rename_map[c] = f"efw_area{num}"
    raw = raw.rename(columns=rename_map)

    keep = ["iso3", "year", "efw_summary"] + [c for c in EFW_AREA_COLUMNS if c in raw.columns]
    df = raw[[c for c in keep if c in raw.columns]].dropna(subset=["iso3", "year"])
    df["year"] = df["year"].astype(int)
    return df
