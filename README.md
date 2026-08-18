# Wachstumsprognose-KI

Konzept + lauffähige Implementierung einer einfachen KI, die für ein Land eine
**Wachstumsprognose für die nächsten 12 Monate** erstellt, trainiert auf Daten von **150 Ländern**.

---

## 1. Architektur

Eingabe: ein Merkmalsvektor `x ∈ Rⁿ` pro Land/Jahr (siehe Abschnitt 3 für die genauen Felder).

Die Kern-Schicht (`src/model.py`, Klasse `HybridLayer`) verarbeitet `x` über **zwei parallele Zweige**,
die anschließend addiert werden:

```
                ┌──────────────────────────────┐
                │   Branch A (Vektor-Zweig)     │
        ┌──────►│   a = w1 ⊙ x                  │───┐
        │       │   ein Parameter pro Dimension │   │
   x ───┤       └──────────────────────────────┘   ▼
        │                                          (a + b) ── y
        │       ┌──────────────────────────────┐   ▲
        └──────►│   Branch B (Matrix-Zweig)     │   │
                │   b = g ⊙ (W2 · x)            │───┘
                │   Matrixmultiplikation +       │
                │   zusätzlicher Zeilen-Gewicht  │
                │   -Parameter g                 │
                └──────────────────────────────┘
```

* **Branch A** — elementweise Vektor-Multiplikation: `x` wird mit einem Parametervektor `w1`
  (ein Gewicht pro Dimension) elementweise multipliziert. Das entspricht einer Diagonalmatrix.
* **Branch B** — volle Matrixmultiplikation `W2 · x`, danach wird jede resultierende Zeile
  zusätzlich mit einem eigenen Gewicht `g` skaliert (`g ⊙ (W2·x)`).
* Beide Zweige werden **einfach addiert**: `y = a + b`.

Das ist die "eine Schicht" der KI. Für eine **skalare** Wachstumsprognose (eine Zahl in %)
hängt `GrowthForecastNet` danach nur eine minimale lineare Reduktion (`nn.Linear(n, 1)`) an —
kein zusätzlicher "Layer" im eigentlichen Sinn, sondern nur die Projektion von `y ∈ Rⁿ` auf eine Zahl.

Das Design ist bewusst erweiterbar: mehrere `HybridLayer` lassen sich später stapeln, ohne die
Kernidee (Vektor-Zweig + Matrix-Zweig + Addition) zu ändern.

## 2. Trainingsziel

`y = BIP-Wachstum des Landes im Jahr t+1 (%)`, vorhergesagt aus allen Merkmalen des Jahres `t`.
Verlustfunktion: MSE. Optimierer: Adam.

## 3. Datenquellen (alle über APIs, live abgerufen)

| Kategorie | Quelle | Felder |
|---|---|---|
| Historisches Wachstum | World Bank API (`api.worldbank.org`, kein Key nötig) | `NY.GDP.MKTP.KD.ZG` |
| Historische Inflation | World Bank API | `FP.CPI.TOTL.ZG` |
| Economic Freedom Index (alle Teilindizes) | Fraser Institute EFW-Datensatz | 5 Hauptbereiche (`efw_area1`…`efw_area5`) + Gesamtscore |
| Bedeutendste Branchen | World Bank API | Wertschöpfungsanteile Industrie/verarb. Gewerbe/Dienstleistung/Landwirtschaft am BIP |
| Branchenentwicklung | World Bank API | dieselben Anteile über Zeit (Trend im Modell implizit über Trainingshistorie) |
| Weitere ökonomische Daten | World Bank API | Exportquote, Investitionsquote, Arbeitslosigkeit, Staatsverschuldung, FDI-Zuflüsse, Bevölkerungswachstum |

Alle World-Bank-Indikatoren sind in `src/worldbank.py` (`INDICATORS`) definiert und werden zur
Laufzeit per HTTP abgerufen — keine Zugangsdaten notwendig.

**EFW-Sonderfall:** Die Fraser-Institute-Website blockiert automatisierte Downloads
(getestet: HTTP 403). Es gibt dafür keine offene Live-API. Lösung: Die Excel-Datei wird
**einmal manuell** heruntergeladen (Link im Colab-Notebook) und dann im Notebook hochgeladen bzw.
optional dauerhaft im Repo unter `data/raw/efw.xlsx` abgelegt. `src/efw_loader.py` parst daraus
alle 5 Hauptbereiche.

## 4. Länderauswahl

`src/countries.py` enthält 150 ISO3-Ländercodes mit i. d. R. guter Datenabdeckung bei der
World Bank (große und mittlere Volkswirtschaften aller Kontinente, keine Aggregate wie "World").

## 5. Trainingsablauf

1. `src/build_dataset.py` holt für alle 150 Länder alle Indikatoren + EFW-Werte und baut ein
   Panel (Land × Jahr) mit Zielspalte "Wachstum im Folgejahr".
2. Zeitlicher Split **ohne Leakage**: Training bis 2017, Validierung 2018–2020, Test ab 2021.
3. Z-Score-Normalisierung aller Merkmale (Statistiken nur aus dem Trainingsanteil berechnet
   und in `data/norm_stats.json` gespeichert — wichtig für spätere Inferenz).
4. `src/train.py` trainiert `GrowthForecastNet`, wählt das beste Modell nach Validierungsfehler
   und speichert es inkl. Normalisierungsstatistiken in einer einzigen Datei: `data/growth_model.pt`.

## 6. Nutzung / Inferenz

`src/predict.py` lädt `growth_model.pt`, holt für ein einzelnes Land die aktuellsten verfügbaren
Werte live über die World-Bank-API, normalisiert sie mit den gespeicherten Statistiken und gibt
die Wachstumsprognose für das Folgejahr aus:

```bash
python src/predict.py DEU
```

## 7. Training auf Google Colab

Notebook: [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb)
Direkt in Colab öffnen:
**https://colab.research.google.com/github/Flo3200/growth-forecast-ai/blob/main/notebooks/train_colab.ipynb**

Das Notebook klont dieses Repo, installiert die Abhängigkeiten, lässt dich die EFW-Datei
hochladen, trainiert das Modell auf allen 150 Ländern und bietet zwei Wege, das trainierte
Modell dauerhaft zu speichern:

* **Google Drive** (einfach, kein Token nötig), oder
* **Zurück ins GitHub-Repo committen** (braucht einen Personal-Access-Token, in Colab als
  Secret `GH_TOKEN` hinterlegt) — dann ist das trainierte Modell direkt im Repo unter
  `data/growth_model.pt` verfügbar und von überall mit `git pull` bzw. `predict.py` nutzbar.

## 8. Projektstruktur

```
src/
  model.py          Ein-Schicht-Hybridmodell (Vektor-Zweig + Matrix-Zweig)
  countries.py       150 Trainingsländer
  worldbank.py        World-Bank-API-Anbindung
  efw_loader.py        Economic-Freedom-Index-Parser
  build_dataset.py       Panel-Aufbau + Split + Normalisierung
  train.py                 Trainingsschleife, speichert data/growth_model.pt
  predict.py                 Inferenz für ein einzelnes Land
notebooks/
  train_colab.ipynb   Colab-Notebook fürs Training
data/
  norm_stats.json     Normalisierungsstatistiken (aus Training)
  growth_model.pt     Trainiertes Modell (state_dict)
```
