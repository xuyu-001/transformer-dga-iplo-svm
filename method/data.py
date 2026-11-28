from __future__ import annotations

from pathlib import Path

from typing import Iterable

import numpy as np

import pandas as pd

DEFAULT_GAS_COLUMNS = ("H2", "CH4", "C2H2", "C2H4", "C2H6", "CO", "CO2")

def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    epsilon = 1e-9
    return (numerator + epsilon) / (denominator.abs() + epsilon)

def build_fault_features(
    frame: pd.DataFrame,
    target_column: str = "label",
    gas_columns: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Build leakage-safe DGA features.

    The function only transforms each row independently. No target-dependent
    encoding is used. Ratio features follow common DGA practice and are added
    together with log concentrations and gas fractions.
    """
    if target_column not in frame:
        raise KeyError(f"Target column '{target_column}' is absent.")
    gases = list(gas_columns or DEFAULT_GAS_COLUMNS)
    missing = [column for column in gases if column not in frame]
    if len(missing) == len(gases):
        numeric = frame.drop(columns=[target_column]).select_dtypes(include="number")
        if numeric.shape[1] < 3:
            raise ValueError(
                "Fault data needs named DGA gases or at least three numeric feature columns."
            )
        gases = list(numeric.columns)
    else:
        if missing:
            gases = [column for column in gases if column in frame]
        if len(gases) < 3:
            raise ValueError("At least three DGA gas columns are required.")

    raw = frame[gases].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    if (raw < 0).any().any():
        raise ValueError("DGA gas concentrations must be non-negative.")

    features = pd.DataFrame(index=frame.index)
    for column in gases:
        features[f"{column}_raw"] = raw[column]
        features[f"{column}_log1p"] = np.log1p(raw[column])

    total = raw.sum(axis=1).replace(0.0, np.nan)
    for column in gases:
        features[f"{column}_fraction"] = (raw[column] / total).fillna(0.0)

    ratio_pairs = [
        ("CH4", "H2"),
        ("C2H2", "C2H4"),
        ("C2H4", "C2H6"),
        ("C2H2", "CH4"),
        ("CO2", "CO"),
    ]
    if all(left in raw and right in raw for left, right in ratio_pairs):
        for left, right in ratio_pairs:
            ratio = _safe_ratio(raw[left], raw[right])
            features[f"log1p_{left}_to_{right}"] = np.log1p(ratio)

    features = features.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    target = frame[target_column]
    return features.astype(float), target
