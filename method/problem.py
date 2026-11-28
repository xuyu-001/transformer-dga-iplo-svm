from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np


class EvaluationBudgetExceeded(RuntimeError):
    """Raised when an optimizer attempts to exceed its declared budget."""


@dataclass
class OptimizationProblem:
    """A bounded single-objective problem with an evaluation cache.

    All optimizers minimize the objective. Cached evaluations are free with
    respect to the reported evaluation count, which keeps equal-budget
    comparisons meaningful when a metaheuristic revisits a candidate.
    """

    objective: Callable[[np.ndarray], float]
    lower_bounds: Sequence[float]
    upper_bounds: Sequence[float]
    max_evaluations: int
    name: str = "objective"
    cache_enabled: bool = True

    def __post_init__(self) -> None:
        self.lower = np.asarray(self.lower_bounds, dtype=float)
        self.upper = np.asarray(self.upper_bounds, dtype=float)
        if self.lower.ndim != 1 or self.upper.ndim != 1:
            raise ValueError("Bounds must be one-dimensional.")
        if self.lower.shape != self.upper.shape:
            raise ValueError("Lower and upper bounds must have equal shape.")
        if np.any(self.lower >= self.upper):
            raise ValueError("Every lower bound must be smaller than its upper bound.")
        if self.max_evaluations <= 0:
            raise ValueError("max_evaluations must be positive.")
        self.dimension = int(self.lower.size)
        self._cache: dict[tuple[float, ...], float] = {}
        self.n_evaluations = 0
        self.cache_hits = 0

    def clip(self, x: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(x, dtype=float), self.lower, self.upper)

    def reflect(self, x: np.ndarray) -> np.ndarray:
        """Reflect positions into bounds, then clip any residual overshoot."""
        values = np.asarray(x, dtype=float).copy()
        span = self.upper - self.lower
        for _ in range(2):
            below = values < self.lower
            above = values > self.upper
            values = np.where(below, 2.0 * self.lower - values, values)
            values = np.where(above, 2.0 * self.upper - values, values)
        return np.clip(values, self.lower, self.upper + np.finfo(float).eps * span)

    def evaluate(self, x: np.ndarray) -> float:
        if self.n_evaluations >= self.max_evaluations:
            raise EvaluationBudgetExceeded(
                f"Evaluation budget {self.max_evaluations} exhausted."
            )
        vector = self.clip(x)
        key = tuple(np.round(vector, decimals=12))
        if self.cache_enabled and key in self._cache:
            self.cache_hits += 1
            return self._cache[key]
        self.n_evaluations += 1
        value = float(self.objective(vector))
        if not np.isfinite(value):
            value = float("inf")
        if self.cache_enabled:
            self._cache[key] = value
        return value

    @property
    def remaining_evaluations(self) -> int:
        return max(0, self.max_evaluations - self.n_evaluations)
