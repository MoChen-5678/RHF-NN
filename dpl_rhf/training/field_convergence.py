"""Windowed changes of local Sigma +/- fields, expressed in MeV.

This is an iteration-stability criterion, not an error against a reference or
a certificate of RHF stationarity. Callers must convert backend fields from
fm^-1 to MeV using hbar*c before passing them here. The first and last radial
nodes are excluded from the norm, matching the RHFB convergence convention.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping
import math

import numpy as np


SIGMA_FIELD_NAMES = tuple(
    f"Sigma_{sign}_{species}_total_local"
    for species in ("n", "p") for sign in ("plus", "minus")
)


class SigmaConvergenceTracker:
    """Track four complete radial fields in order n+, n-, p+, p-.

    ``update(fields_mev)`` accepts a (4, radial_points) array or a mapping
    containing ``SIGMA_FIELD_NAMES``. All inputs must already be in MeV.
    The first window change is available after ``window + 1`` observations.
    Missing changes are returned as None, so states and diagnostics serialize
    as standard JSON without NaN. Call update exactly once per evaluated state.
    """

    def __init__(self, threshold_kev: float = 1.0, window: int = 10,
                 patience: int = 20):
        if isinstance(threshold_kev, bool) or not math.isfinite(threshold_kev) or threshold_kev <= 0:
            raise ValueError("threshold_kev must be finite and positive")
        for name, value in (("window", window), ("patience", patience)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.threshold_kev = float(threshold_kev)
        self.window = window
        self.patience = patience
        self._history: deque[np.ndarray] = deque(maxlen=window + 1)
        self.updates = 0
        self.streak = 0

    @property
    def converged(self) -> bool:
        return self.streak >= self.patience

    @property
    def config(self) -> dict:
        return dict(threshold_kev=self.threshold_kev, window=self.window,
                    patience=self.patience)

    def update(self, fields_mev) -> dict:
        if isinstance(fields_mev, Mapping):
            fields_mev = np.stack([fields_mev[name] for name in SIGMA_FIELD_NAMES])
        fields = np.asarray(fields_mev, dtype=np.float64)
        if fields.ndim != 2 or fields.shape[0] != 4 or fields.shape[1] < 3:
            raise ValueError("fields_mev must contain four complete radial fields with at least 3 nodes")
        if not np.isfinite(fields).all():
            raise ValueError("fields_mev must be finite, including boundary nodes")
        current = fields[:, 1:-1].copy()
        if self._history and current.shape != self._history[-1].shape:
            raise ValueError("radial grid shape changed; start a new convergence tracker")
        step_change = (1000.0 * float(np.abs(current - self._history[-1]).max())
                       if self._history else None)
        # At most window previous observations are needed for the next update.
        previous = self._history[-self.window] if len(self._history) >= self.window else None
        window_change = (1000.0 * float(np.abs(current - previous).max())
                         if previous is not None else None)
        if any(value is not None and not math.isfinite(value)
               for value in (step_change, window_change)):
            raise ValueError("field change overflowed; convergence state was not updated")
        self._history.append(current)
        self.updates += 1
        self.streak = (self.streak + 1 if window_change is not None
                       and window_change < self.threshold_kev else 0)
        return dict(sigma_step_change_kev=step_change,
                    sigma_window_change_kev=window_change,
                    sigma_convergence_streak=self.streak,
                    sigma_converged=self.converged)

    def state_dict(self) -> dict:
        """Return a detached, JSON-compatible checkpoint, storing interior MeV."""
        return dict(version=1, config=self.config, updates=self.updates,
                    streak=self.streak,
                    interior_fields_mev=[value.tolist() for value in self._history])

    def load_state_dict(self, state: dict) -> None:
        """Restore matching settings; changing the criterion requires a reset."""
        if state.get("version") != 1 or state.get("config") != self.config:
            raise ValueError("incompatible Sigma convergence checkpoint version or configuration")
        updates, streak = state.get("updates"), state.get("streak")
        for name, value in (("updates", updates), ("streak", streak)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"checkpoint {name} must be a nonnegative integer")
        if streak > max(0, updates - self.window):
            raise ValueError("checkpoint streak exceeds available window comparisons")
        raw = state.get("interior_fields_mev")
        if not isinstance(raw, list) or len(raw) != min(updates, self.window + 1):
            raise ValueError("checkpoint field history length does not match update count")
        history = [np.asarray(value, dtype=np.float64).copy() for value in raw]
        for value in history:
            if (value.ndim != 2 or value.shape[0] != 4 or value.shape[1] < 1
                    or not np.isfinite(value).all() or value.shape != history[0].shape):
                raise ValueError("checkpoint fields must be finite and have matching (4, interior_nodes) shapes")
        if streak and 1000.0 * float(np.abs(history[-1] - history[0]).max()) >= self.threshold_kev:
            raise ValueError("checkpoint streak conflicts with its last window change")
        self._history = deque(history, maxlen=self.window + 1)
        self.updates, self.streak = updates, streak

    @classmethod
    def from_state_dict(cls, state: dict) -> SigmaConvergenceTracker:
        tracker = cls(**state["config"])
        tracker.load_state_dict(state)
        return tracker
