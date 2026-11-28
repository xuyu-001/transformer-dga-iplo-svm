from __future__ import annotations

from dataclasses import dataclass

from typing import Literal

import warnings

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    recall_score,
    r2_score,
)

from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, TimeSeriesSplit

from sklearn.pipeline import Pipeline

from sklearn.preprocessing import StandardScaler

from sklearn.svm import SVC, SVR

TaskType = Literal["fault", "load"]

@dataclass(frozen=True)
class ParameterSpace:
    task: TaskType

    @property
    def lower_bounds(self) -> np.ndarray:
        if self.task == "fault":
            return np.asarray([-2.0, -5.0])
        return np.asarray([-1.0, -5.0, -4.0])

    @property
    def upper_bounds(self) -> np.ndarray:
        if self.task == "fault":
            return np.asarray([3.0, 1.0])
        return np.asarray([4.0, 1.0, 0.3])

    def decode(self, position: np.ndarray) -> dict[str, float]:
        values = np.asarray(position, dtype=float)
        if self.task == "fault":
            return {
                "C": float(10.0 ** values[0]),
                "gamma": float(10.0 ** values[1]),
            }
        return {
            "C": float(10.0 ** values[0]),
            "gamma": float(10.0 ** values[1]),
            "epsilon": float(10.0 ** values[2]),
        }

def _build_pipeline(task: TaskType, params: dict[str, float], seed: int) -> Pipeline:
    scaler = StandardScaler()
    if task == "fault":
        model = SVC(
            kernel="rbf",
            C=params["C"],
            gamma=params["gamma"],
            class_weight="balanced",
            random_state=seed,
        )
    else:
        model = SVR(
            kernel="rbf",
            C=params["C"],
            gamma=params["gamma"],
            epsilon=params["epsilon"],
        )
    return Pipeline([("scale", scaler), ("model", model)])

def _fold_splits(
    task: TaskType,
    y: np.ndarray,
    n_splits: int,
    seed: int,
    groups: np.ndarray | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    if task == "fault":
        _, counts = np.unique(y, return_counts=True)
        if counts.size < 2 or int(counts.min()) < 2:
            raise ValueError(
                "Each fault class needs at least two samples for stratified CV."
            )
        requested = int(n_splits)
        n_splits = min(requested, int(counts.min()))
        if n_splits < requested:
            warnings.warn(
                f"Reduced CV folds from {requested} to {n_splits} because the "
                "smallest class has too few samples.",
                stacklevel=2,
            )
        if groups is not None:
            if len(groups) != len(y):
                raise ValueError("groups and y must have the same length.")
            splitter = StratifiedGroupKFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=seed,
            )
            return list(splitter.split(np.zeros(len(y)), y, groups))
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    else:
        splitter = TimeSeriesSplit(n_splits=n_splits)
    return list(splitter.split(np.zeros(len(y)), y))

def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
    }

def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    scale = float(np.mean(np.abs(y_true))) or 1.0
    return {
        "rmse": rmse,
        "nrmse": rmse / scale,
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }

class SVMTuningObjective:
    """Cross-validated SVM objective with preprocessing inside each fold."""

    def __init__(
        self,
        task: TaskType,
        x: np.ndarray,
        y: np.ndarray,
        n_splits: int,
        seed: int,
        groups: np.ndarray | None = None,
    ) -> None:
        self.task = task
        self.x = np.asarray(x)
        self.y = np.asarray(y)
        self.n_splits = int(n_splits)
        self.seed = int(seed)
        self.groups = groups
        self.parameter_space = ParameterSpace(task)
        self.folds = _fold_splits(
            task,
            self.y,
            self.n_splits,
            self.seed,
            groups=self.groups,
        )
        self.last_fold_scores: list[float] = []

    def __call__(self, position: np.ndarray) -> float:
        params = self.parameter_space.decode(position)
        scores: list[float] = []
        for fold_index, (train_index, valid_index) in enumerate(self.folds):
            pipeline = _build_pipeline(self.task, params, self.seed + fold_index)
            pipeline.fit(self.x[train_index], self.y[train_index])
            prediction = pipeline.predict(self.x[valid_index])
            if self.task == "fault":
                score = classification_metrics(
                    self.y[valid_index], prediction
                )["macro_f1"]
                scores.append(score)
            else:
                score = -regression_metrics(self.y[valid_index], prediction)["nrmse"]
                scores.append(score)
        self.last_fold_scores = scores
        mean_score = float(np.mean(scores))
        # All optimizers minimize. The primary score is reported separately.
        return -mean_score

def fit_and_evaluate(
    task: TaskType,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    params: dict[str, float],
    seed: int,
) -> tuple[dict[str, float], np.ndarray]:
    pipeline = _build_pipeline(task, params, seed)
    pipeline.fit(x_train, y_train)
    prediction = pipeline.predict(x_test)
    if task == "fault":
        metrics = classification_metrics(y_test, prediction)
    else:
        metrics = regression_metrics(y_test, prediction)
    return metrics, np.asarray(prediction)
