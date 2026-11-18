"""Equations (2)--(6) and Table A4 of FreeSpeed, arXiv:2610.05734v1.

The paper does not specify the interpolation kernel, rounding ties, or zero-norm
cosines. Our choices are explicit: left-hold resampling on k*rho, round-half-up,
and inconsistency=1 for an adjacent pair containing a near-zero translation.
"""

from dataclasses import dataclass
import math

import numpy as np


# rho: (f_s, f_c), transcribed from Appendix C, Table A4.
ENDPOINTS = {
    0.2: (0.20, 0.35), 0.3: (0.30, 0.50), 0.5: (0.50, 0.80),
    1.0: (1.00, 1.00), 1.5: (1.35, 1.00), 2.0: (1.80, 1.00),
    3.0: (2.70, 1.00), 4.0: (3.60, 1.00),
}


def validate_actions(actions):
    array = np.asarray(actions, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 7 or len(array) == 0:
        raise ValueError("actions must be a nonempty (N, 7) array: xyz, rotvec, gripper")
    if not np.isfinite(array).all():
        raise ValueError("actions must be finite")
    return array


def paper_rate(rate):
    rate = float(rate)
    for supported in ENDPOINTS:
        if math.isclose(rate, supported, rel_tol=0, abs_tol=1e-9):
            return supported
    raise ValueError(f"rate must be one of {tuple(ENDPOINTS)}; got {rate}")


def cosine_inconsistency(translations, epsilon=1e-9):
    """Maximum adjacent directional disagreement, before temporal resampling.

    Zero-containing pairs receive 1 (conservative, rather than inventing a
    direction); a one-action prefix also receives 1 because no pair exists.
    """
    values = np.asarray(translations, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3 or len(values) == 0:
        raise ValueError("translations must have shape (N, 3), N >= 1")
    if not np.isfinite(values).all() or not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("translations and positive epsilon must be finite")
    if len(values) == 1:
        return 1.0
    lengths = np.linalg.norm(values, axis=1)
    valid = (lengths[:-1] > epsilon) & (lengths[1:] > epsilon)
    disagreement = np.ones(len(values) - 1)
    first = values[:-1][valid] / lengths[:-1][valid, None]
    second = values[1:][valid] / lengths[1:][valid, None]
    disagreement[valid] = 1 - np.clip(np.sum(first * second, axis=1), -1, 1)
    return float(np.max(disagreement))


@dataclass(frozen=True)
class FreeSpeedConfig:
    execution_horizon: int = 8
    decay: float = 50.0
    epsilon: float = 1e-9

    def __post_init__(self):
        if type(self.execution_horizon) is not int or self.execution_horizon < 1:
            raise ValueError("execution_horizon must be a positive integer")
        for name in ("decay", "epsilon"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True)
class ProcessedChunk:
    actions: np.ndarray
    source_indices: np.ndarray
    rate: float
    inconsistency: float
    scale: float
    source_horizon: int
    method: str

    def metadata(self):
        return {
            "method": self.method, "rate": self.rate,
            "inconsistency": self.inconsistency, "scale": self.scale,
            "source_horizon": self.source_horizon,
            "output_horizon": len(self.actions),
            "source_indices": self.source_indices.tolist(),
        }


class FreeSpeed:
    def __init__(self, config=None):
        self.config = config or FreeSpeedConfig()

    def process(self, actions, rate=1.0, *, method="freespeed"):
        """Process unnormalized *per-step* increments, never absolute poses.

        Returns M commands; callers execute all M at the original waypoint
        period, then replan. They must not pad back to H or divide time by rho.
        `wo_cr` is the paper's f=rho ablation; `reference` only permits rho=1.
        """
        values = validate_actions(actions)
        horizon = self.config.execution_horizon
        if len(values) < horizon:
            raise ValueError(f"policy returned {len(values)} actions, need {horizon}")
        rate = paper_rate(rate)
        if method not in ("freespeed", "wo_cr", "reference"):
            raise ValueError("method must be freespeed, wo_cr, or reference")
        if method == "reference" and rate != 1.0:
            raise ValueError("reference requires rate=1")
        prefix = values[:horizon]
        ci = cosine_inconsistency(prefix[:, :3], self.config.epsilon)
        fast, conservative = ENDPOINTS[rate]
        scale = conservative + (fast - conservative) * math.exp(-self.config.decay * ci)
        if method == "wo_cr":
            scale = rate
        count = max(1, int(math.floor(horizon / rate + 0.5)))
        # k*rho starts at the first predicted increment (zero-based index 0).
        indices = np.minimum(np.floor(np.arange(count) * rate + 1e-12).astype(int), horizon - 1)
        output = prefix[indices].copy()
        output[:, :6] *= scale
        return ProcessedChunk(output, indices, rate, ci, scale, horizon, method)

