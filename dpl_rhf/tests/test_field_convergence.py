import json

import numpy as np
import pytest

from dpl_rhf.training.field_convergence import (
    SIGMA_FIELD_NAMES, SigmaConvergenceTracker,
)


def fields(value=0.):
    return np.full((4, 5), value, dtype=np.float64)


def test_window_patience_and_oscillation_reset():
    tracker = SigmaConvergenceTracker(window=2, patience=2)
    assert tracker.update(fields())["sigma_window_change_kev"] is None
    assert tracker.update(fields(.0002))["sigma_step_change_kev"] == pytest.approx(.2)
    first = tracker.update(fields(.0004))
    assert first["sigma_window_change_kev"] == pytest.approx(.4)
    assert first["sigma_convergence_streak"] == 1
    assert not first["sigma_converged"]
    assert tracker.update(fields(.0006))["sigma_converged"]
    assert not tracker.update(fields(.004))["sigma_converged"]
    assert tracker.streak == 0


def test_strict_threshold_and_all_four_channels():
    tracker = SigmaConvergenceTracker(window=1, patience=1)
    tracker.update(fields())
    values = fields()
    values[3, 3] = .001
    report = tracker.update(values)
    assert report["sigma_window_change_kev"] == 1.
    assert not report["sigma_converged"]
    assert tracker.update(values)["sigma_converged"]


def test_boundaries_excluded_mapping_supported_and_input_copied():
    tracker = SigmaConvergenceTracker(window=1, patience=1)
    values = fields()
    tracker.update(dict(zip(SIGMA_FIELD_NAMES, values)))
    values[:, (0, -1)] = 1.e6
    assert tracker.update(values)["sigma_window_change_kev"] == 0.
    values[:, 2] = 1.
    assert tracker.update(values)["sigma_window_change_kev"] == 1000.


@pytest.mark.parametrize("index", [(0, 0), (2, 2)])
@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_nonfinite_input_fails_without_mutating_state(index, invalid):
    tracker = SigmaConvergenceTracker(window=1, patience=1)
    tracker.update(fields())
    before = tracker.state_dict()
    values = fields()
    values[index] = invalid
    with pytest.raises(ValueError, match="finite"):
        tracker.update(values)
    assert tracker.state_dict() == before


def test_json_resume_identical_across_ring_wrap_and_nonzero_streak():
    tracker = SigmaConvergenceTracker(window=3, patience=4)
    sequence = [fields(i*.0001) for i in range(12)]
    for value in sequence[:5]:
        tracker.update(value)
    restored = SigmaConvergenceTracker.from_state_dict(
        json.loads(json.dumps(tracker.state_dict(), allow_nan=False)))
    assert restored.streak == 2
    for value in sequence[5:]:
        assert restored.update(value) == tracker.update(value)
        assert restored.state_dict() == tracker.state_dict()


@pytest.mark.parametrize("kwargs", [dict(window=0), dict(window=1.5),
    dict(patience=True), dict(patience=0), dict(threshold_kev=0),
    dict(threshold_kev=float("nan")), dict(threshold_kev=float("inf"))])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        SigmaConvergenceTracker(**kwargs)


def test_checkpoint_settings_and_grid_shape_checked():
    tracker = SigmaConvergenceTracker(window=2, patience=2)
    tracker.update(fields())
    with pytest.raises(ValueError, match="configuration"):
        SigmaConvergenceTracker(window=3).load_state_dict(tracker.state_dict())
    with pytest.raises(ValueError, match="shape changed"):
        tracker.update(np.zeros((4, 6)))
    state = tracker.state_dict()
    state["updates"] = 3
    with pytest.raises(ValueError, match="history length"):
        tracker.load_state_dict(state)
