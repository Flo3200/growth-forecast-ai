"""
Hybrid-Layer für die Wachstumsprognose-KI.

Architektur (wie im Konzept beschrieben):

  x  --------------------------------------> Branch A: a = w1 ⊙ x            (elementweise Vektor-Multiplikation,
                                                                                 ein Parameter pro Dimension)
  x  -> Matrixmultiplikation W2 @ x -------> Branch B: b = g ⊙ (W2 @ x)      (ein zusätzlicher Gewichtungs-
                                                                                 Parameter pro Zeile/Ausgang)
  y = a + b

Der Vektor x wird also "kopiert" und beiden Zweigen zugeführt. Zweig A skaliert jede Eingabedimension
unabhängig (Diagonal-Gewicht), Zweig B kombiniert alle Eingabedimensionen linear (volle Matrix) und
gewichtet danach jede Ausgabezeile zusätzlich mit einem eigenen Parameter g. Beide Zweige werden
elementweise addiert. Das ist die "eine Schicht" der KI.

Für eine skalare 1-Jahres-Wachstumsprognose wird danach ein minimaler Ausgabekopf (Summation über die
gewichteten Dimensionen + Bias) angehängt. Das ist bewusst kein zweiter "Layer" im klassischen Sinn,
sondern nur die Reduktion des n-dimensionalen Outputs auf eine Zahl.
"""

import torch
import torch.nn as nn


class HybridLayer(nn.Module):
    """Ein-Schicht-Kern: elementweise Vektor-Multiplikation + gewichtete Matrixmultiplikation, addiert."""

    def __init__(self, n_features: int):
        super().__init__()
        # Branch A: ein Parameter pro Dimension (Diagonal-Gewicht)
        self.w1 = nn.Parameter(torch.randn(n_features) * 0.1)

        # Branch B: volle Matrix (n x n) + ein zusätzlicher Zeilen-Gewichtungsparameter
        self.W2 = nn.Parameter(torch.randn(n_features, n_features) * (1.0 / n_features**0.5))
        self.g = nn.Parameter(torch.ones(n_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, n_features)
        a = self.w1 * x                          # elementweise Vektor-Multiplikation
        b = self.g * (x @ self.W2.T)             # Matrixmultiplikation, danach Zeilen-Gewichtung
        return a + b                             # simple Addition beider Zweige


class GrowthForecastNet(nn.Module):
    """HybridLayer + minimaler Ausgabekopf -> skalare Wachstumsprognose (nächstes Jahr, in %)."""

    def __init__(self, n_features: int):
        super().__init__()
        self.core = HybridLayer(n_features)
        self.readout = nn.Linear(n_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.core(x)
        return self.readout(y).squeeze(-1)
