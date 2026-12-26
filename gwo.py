"""Pure NumPy implementation of Grey Wolf Optimization (GWO).

Reference:
    Mirjalili, S., Mirjalili, S. M., & Lewis, A. (2014).
    Grey Wolf Optimizer. Advances in Engineering Software, 69, 46-61.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np


class GreyWolfOptimizer:
    """Minimize an objective function using Grey Wolf Optimization.

    Tracks the alpha (best), beta (second best), and delta (third best) wolves
    and updates the pack using linearly decaying control parameter `a` from
    2.0 down to 0.0 across iterations.

    Args:
        objective_func: Callable taking a 1D NumPy vector and returning a scalar
            fitness score to minimize.
        bounds: Sequence of ``(lower, upper)`` tuples defining the search space
            for each dimension.
        num_wolves: Number of search agents in the pack (must be >= 3).
        max_iter: Number of optimization iterations (must be >= 1).
        seed: Optional random seed for reproducibility.
        verbose: Whether to print progress after each iteration.
    """

    def __init__(
        self,
        objective_func: Callable[[np.ndarray], float],
        bounds: Sequence[Tuple[float, float]],
        num_wolves: int = 5,
        max_iter: int = 4,
        seed: Optional[int] = 42,
        verbose: bool = True,
    ) -> None:
        if not bounds:
            raise ValueError("bounds must contain at least one (low, high) pair.")
        if num_wolves < 3:
            raise ValueError("num_wolves must be at least 3 to track alpha, beta, and delta.")
        if max_iter < 1:
            raise ValueError("max_iter must be at least 1.")

        self.objective_func = objective_func
        self.bounds = np.asarray(bounds, dtype=np.float64)
        if self.bounds.ndim != 2 or self.bounds.shape[1] != 2:
            raise ValueError("bounds must be a sequence of (low, high) pairs.")

        self.lb = self.bounds[:, 0]
        self.ub = self.bounds[:, 1]
        if np.any(self.lb >= self.ub):
            raise ValueError("Each lower bound must be strictly less than its upper bound.")

        self.dim = self.bounds.shape[0]
        self.num_wolves = int(num_wolves)
        self.max_iter = int(max_iter)
        self.rng = np.random.default_rng(seed)
        self.verbose = verbose

        # Hierarchy leaders (positions and fitness scores)
        self.alpha_pos = np.zeros(self.dim, dtype=np.float64)
        self.alpha_score = float("inf")

        self.beta_pos = np.zeros(self.dim, dtype=np.float64)
        self.beta_score = float("inf")

        self.delta_pos = np.zeros(self.dim, dtype=np.float64)
        self.delta_score = float("inf")

        self.convergence_history: List[float] = []
        self.positions: Optional[np.ndarray] = None

    def _update_hierarchy(self, position: np.ndarray, fitness: float) -> None:
        """Update alpha, beta, and delta wolves given a candidate evaluation."""
        if fitness < self.alpha_score:
            self.delta_score = self.beta_score
            self.delta_pos = self.beta_pos.copy()
            self.beta_score = self.alpha_score
            self.beta_pos = self.alpha_pos.copy()
            self.alpha_score = fitness
            self.alpha_pos = position.copy()
        elif fitness < self.beta_score:
            self.delta_score = self.beta_score
            self.delta_pos = self.beta_pos.copy()
            self.beta_score = fitness
            self.beta_pos = position.copy()
        elif fitness < self.delta_score:
            self.delta_score = fitness
            self.delta_pos = position.copy()

    def _encircle_update(
        self, wolf: np.ndarray, leader: np.ndarray, a: float
    ) -> np.ndarray:
        """Compute candidate position guided by a single leader wolf."""
        r1 = self.rng.random(self.dim)
        r2 = self.rng.random(self.dim)
        A = 2.0 * a * r1 - a
        C = 2.0 * r2
        D = np.abs(C * leader - wolf)
        return leader - A * D

    def optimize(
        self,
        callback: Optional[Callable[[int, np.ndarray, float, float], None]] = None,
    ) -> Tuple[np.ndarray, float, List[float]]:
        """Run the Grey Wolf Optimization loop.

        Args:
            callback: Optional callable invoked each iteration with
                ``(iteration_idx, best_position, best_fitness, a_value)``.

        Returns:
            Tuple of ``(best_position, best_fitness, convergence_history)``.
        """
        # Initialize pack uniformly inside search bounds
        self.positions = self.rng.uniform(
            low=self.lb,
            high=self.ub,
            size=(self.num_wolves, self.dim),
        )
        self.alpha_score = float("inf")
        self.beta_score = float("inf")
        self.delta_score = float("inf")
        self.convergence_history = []

        for iteration in range(self.max_iter):
            # Evaluate every wolf and update alpha/beta/delta leaders
            for i in range(self.num_wolves):
                candidate = np.clip(self.positions[i], self.lb, self.ub)
                self.positions[i] = candidate
                fitness = float(self.objective_func(candidate))
                if not np.isfinite(fitness):
                    fitness = float("inf")
                self._update_hierarchy(candidate, fitness)

            # Linear decay of control parameter `a` from 2.0 down to 0.0
            a = 2.0 - 2.0 * (iteration / self.max_iter)
            self.convergence_history.append(self.alpha_score)

            if self.verbose:
                print(
                    f"[GWO] Iter {iteration + 1}/{self.max_iter} | "
                    f"a={a:.3f} | Best fitness={self.alpha_score:.5f} | "
                    f"Alpha={np.round(self.alpha_pos, 4).tolist()}"
                )

            if callback is not None:
                callback(iteration, self.alpha_pos.copy(), self.alpha_score, a)

            # Move pack toward consensus of alpha, beta, and delta
            for i in range(self.num_wolves):
                wolf = self.positions[i]
                X1 = self._encircle_update(wolf, self.alpha_pos, a)
                X2 = self._encircle_update(wolf, self.beta_pos, a)
                X3 = self._encircle_update(wolf, self.delta_pos, a)
                self.positions[i] = np.clip((X1 + X2 + X3) / 3.0, self.lb, self.ub)

        return self.alpha_pos.copy(), float(self.alpha_score), list(self.convergence_history)
