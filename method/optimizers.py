from __future__ import annotations

import math

from dataclasses import dataclass, field

from time import perf_counter

from typing import Any

import numpy as np

from .problem import OptimizationProblem

@dataclass
class OptimizerResult:
    optimizer: str
    best_position: np.ndarray
    best_score: float
    convergence: np.ndarray
    n_evaluations: int
    cache_hits: int
    runtime_seconds: float
    metadata: dict[str, Any] = field(default_factory=dict)

class Optimizer:
    name = "optimizer"

    def optimize(self, problem: OptimizationProblem) -> OptimizerResult:
        raise NotImplementedError

    @staticmethod
    def _finish(
        name: str,
        best_x: np.ndarray,
        best_score: float,
        curve: list[float],
        problem: OptimizationProblem,
        started_at: float,
        **metadata: Any,
    ) -> OptimizerResult:
        return OptimizerResult(
            optimizer=name,
            best_position=np.asarray(best_x, dtype=float).copy(),
            best_score=float(best_score),
            convergence=np.asarray(curve, dtype=float),
            n_evaluations=problem.n_evaluations,
            cache_hits=problem.cache_hits,
            runtime_seconds=perf_counter() - started_at,
            metadata=metadata,
        )

def _levy(dimension: int, rng: np.random.Generator, beta: float = 1.5) -> np.ndarray:
    numerator = math.gamma(1.0 + beta) * np.sin(np.pi * beta / 2.0)
    denominator = math.gamma((1.0 + beta) / 2.0) * beta * 2.0 ** ((beta - 1.0) / 2.0)
    sigma = (numerator / denominator) ** (1.0 / beta)
    u = rng.normal(size=dimension) * sigma
    v = rng.normal(size=dimension)
    return u / np.maximum(np.abs(v) ** (1.0 / beta), 1e-12)

class PolarLightsOptimizer(Optimizer):
    """Reference implementation following the authors' released MATLAB code.

    Source: Yuan et al., Neurocomputing (2024),
    DOI 10.1016/j.neucom.2024.128427. The released code uses gyration motion,
    aurora-oval exploration, a particle-collision event, and greedy selection.
    """

    name = "plo"

    def __init__(
        self,
        population_size: int = 30,
        seed: int = 0,
        anchor_position: np.ndarray | None = None,
    ) -> None:
        self.population_size = population_size
        self.rng = np.random.default_rng(seed)
        self.anchor_position = (
            np.asarray(anchor_position, dtype=float)
            if anchor_position is not None
            else None
        )


class AdaptiveStagnationPolarLightsOptimizer(PolarLightsOptimizer):
    """PLO with adaptive step control and stagnation-triggered rescue.

    The adaptive step shrinks as the evaluation budget is consumed. When the
    best score stops improving, the step temporarily expands and the weakest
    candidates are moved away through an opposition/elite restart. Both parts
    can be disabled independently for module ablations.
    """

    name = "iplo_asr"

    def __init__(
        self,
        population_size: int = 30,
        seed: int = 0,
        tent_initialization: bool = False,
        adaptive_step: bool = True,
        stagnation_rescue: bool = True,
        reflection_boundaries: bool = True,
        stagnation_patience: int = 4,
        minimum_step_fraction: float = 0.01,
        maximum_step_fraction: float = 0.20,
        step_decay_power: float = 1.5,
        stagnation_step_gain: float = 2.5,
        rescue_fraction: float = 0.20,
    ) -> None:
        super().__init__(population_size=population_size, seed=seed)
        self.tent_initialization = bool(tent_initialization)
        self.adaptive_step = bool(adaptive_step)
        self.stagnation_rescue = bool(stagnation_rescue)
        self.reflection_boundaries = bool(reflection_boundaries)
        self.stagnation_patience = max(1, int(stagnation_patience))
        self.minimum_step_fraction = float(
            np.clip(minimum_step_fraction, 1e-6, 1.0)
        )
        self.maximum_step_fraction = float(
            np.clip(
                maximum_step_fraction,
                self.minimum_step_fraction,
                1.0,
            )
        )
        self.step_decay_power = max(0.1, float(step_decay_power))
        self.stagnation_step_gain = max(0.0, float(stagnation_step_gain))
        self.rescue_fraction = float(np.clip(rescue_fraction, 0.0, 0.5))

    def _step_scales(
        self,
        progress: float,
        stagnation_counter: int,
    ) -> tuple[float, float]:
        decay = (1.0 - float(np.clip(progress, 0.0, 1.0))) ** self.step_decay_power
        base = self.minimum_step_fraction + (
            self.maximum_step_fraction - self.minimum_step_fraction
        ) * decay
        stagnation_fraction = min(
            1.0,
            stagnation_counter / self.stagnation_patience,
        )
        effective = base * (
            1.0 + self.stagnation_step_gain * stagnation_fraction
        )
        return base, effective

    def optimize(self, problem: OptimizationProblem) -> OptimizerResult:
        self._problem = problem
        started = perf_counter()
        n = min(self.population_size, problem.max_evaluations)
        if self.tent_initialization:
            x = self._tent_population(n, problem.dimension)
        else:
            x = self.rng.uniform(
                problem.lower,
                problem.upper,
                size=(n, problem.dimension),
            )
        fitness = np.asarray([problem.evaluate(particle) for particle in x])
        order = np.argsort(fitness)
        x = x[order]
        fitness = fitness[order]
        best_x = x[0].copy()
        best_score = float(fitness[0])
        curve = [best_score]
        span = problem.upper - problem.lower
        velocity = np.ones_like(x)
        stagnation_counter = 0
        rescue_events = 0
        step_history: list[float] = []

        while problem.remaining_evaluations > 0:
            previous_best = best_score
            x_mean = np.mean(x, axis=0)
            progress = problem.n_evaluations / problem.max_evaluations
            w1 = np.tanh(progress**4)
            w2 = np.exp(-((2.0 * progress) ** 3))
            base_step, effective_step = self._step_scales(
                progress,
                stagnation_counter,
            )
            step_history.append(effective_step)
            x_new = np.empty_like(x)

            for i in range(n):
                a = self.rng.random() / 2.0 + 1.0
                velocity[i] = np.exp(
                    (1.0 - a) / 100.0 * problem.n_evaluations
                )
                velocity[i] = np.clip(velocity[i], 0.5, 5.0)
                if self.adaptive_step:
                    direction = np.clip(
                        self.rng.standard_normal(problem.dimension),
                        -2.5,
                        2.5,
                    )
                    local_search = span * direction * effective_step
                else:
                    local_search = velocity[i]
                center = problem.lower + self.rng.random(problem.dimension) * span
                global_search = _levy(problem.dimension, self.rng) * (
                    x_mean - x[i] + center / 2.0
                )
                x_new[i] = x[i] + (
                    w1 * local_search + w2 * global_search
                ) * self.rng.random(problem.dimension)

            collision_probability = np.sqrt(progress)
            permutation = self.rng.permutation(n)
            for i in range(n):
                if problem.remaining_evaluations <= 0:
                    break
                for j in range(problem.dimension):
                    if (
                        self.rng.random() < 0.05
                        and self.rng.random() < collision_probability
                    ):
                        x_new[i, j] = x[i, j] + np.sin(
                            self.rng.random() * np.pi
                        ) * (x[i, j] - x[permutation[i], j])
                x_new[i] = (
                    problem.reflect(x_new[i])
                    if self.reflection_boundaries
                    else problem.clip(x_new[i])
                )
                candidate_score = problem.evaluate(x_new[i])
                if candidate_score < fitness[i]:
                    x[i] = x_new[i]
                    fitness[i] = candidate_score

            order = np.argsort(fitness)
            x = x[order]
            fitness = fitness[order]
            if fitness[0] < best_score:
                best_x = x[0].copy()
                best_score = float(fitness[0])

            if best_score < previous_best - 1e-12:
                stagnation_counter = 0
            else:
                stagnation_counter += 1

            if (
                self.stagnation_rescue
                and stagnation_counter >= self.stagnation_patience
                and problem.remaining_evaluations > 0
            ):
                rescue_count = max(
                    1,
                    min(
                        n - 1,
                        int(np.ceil(self.rescue_fraction * n)),
                        problem.remaining_evaluations,
                    ),
                )
                jump_scale = max(effective_step, 2.0 * base_step)
                for i in range(n - rescue_count, n):
                    if problem.remaining_evaluations <= 0:
                        break
                    opposition = problem.lower + problem.upper - x[i]
                    elite_jump = best_x + span * np.clip(
                        self.rng.standard_cauchy(problem.dimension),
                        -4.0,
                        4.0,
                    ) * jump_scale
                    rescued = 0.55 * opposition + 0.45 * elite_jump
                    rescued = (
                        problem.reflect(rescued)
                        if self.reflection_boundaries
                        else problem.clip(rescued)
                    )
                    rescued_score = problem.evaluate(rescued)
                    x[i] = rescued
                    fitness[i] = rescued_score
                order = np.argsort(fitness)
                x = x[order]
                fitness = fitness[order]
                if fitness[0] < best_score:
                    best_x = x[0].copy()
                    best_score = float(fitness[0])
                rescue_events += 1
                stagnation_counter = 0

            curve.append(best_score)

        return self._finish(
            self.name,
            best_x,
            best_score,
            curve,
            problem,
            started,
            tent_initialization=self.tent_initialization,
            adaptive_step=self.adaptive_step,
            stagnation_rescue=self.stagnation_rescue,
            reflection_boundaries=self.reflection_boundaries,
            stagnation_patience=self.stagnation_patience,
            minimum_step_fraction=self.minimum_step_fraction,
            maximum_step_fraction=self.maximum_step_fraction,
            stagnation_step_gain=self.stagnation_step_gain,
            rescue_fraction=self.rescue_fraction,
            rescue_events=rescue_events,
            mean_effective_step=(
                float(np.mean(step_history)) if step_history else None
            ),
        )

def problem_scale(unit_values: np.ndarray, problem: OptimizationProblem) -> np.ndarray:
    return problem.lower + unit_values * (problem.upper - problem.lower)
