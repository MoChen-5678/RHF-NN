from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dpl_rhf.rhf import trainer


class ToyNetwork(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.x = torch.nn.Parameter(torch.tensor(0.4, dtype=torch.float64))
        self.blocks = []
        self.positive_projectors = None

    def set_positive_projectors(self, values):
        self.positive_projectors = values

    def forward(self):
        return [{"factors": self.x.reshape(1, 1), "species_sign": torch.tensor(1.),
                 "kappa": torch.tensor(-1), "degeneracy": torch.tensor(2.),
                 "principals": torch.tensor([1]), "occupations": torch.tensor([1.])}]


class ToyBackend:
    def __init__(self):
        self.device = torch.device("cpu")
        self.case = SimpleNamespace(model="PKO2", z=8, n=8, a=16)
        self.params = SimpleNamespace(model="PKO2", mass_n=939., mass_p=939., hbar_c=197.32698)
        self.r = np.array([0.001, .1, .2])
        self.functional = SimpleNamespace(recompute_fock=False)
        self.initialization_block_diagonalizations = self.refresh_block_diagonalizations = 0
        self.refresh_phases = self.training_dirac_solves = 0
        self.initial_channel_gradient_norms = {}
        self.create_graph_flags = []

    def evaluate(self, blocks, *, create_graph=False):
        self.create_graph_flags.append(create_graph)
        x = blocks[0]["factors"].reshape(())
        energy = x.square() * self.case.a
        h = {"n_kappa_-1": x.reshape(1, 1)}
        field = torch.stack([x*10000., x, x*10000.]) / self.params.hbar_c
        return SimpleNamespace(
            blocks=blocks, energy_total_tensor=energy, energy_total_no_com=float(energy.detach()),
            energy_per_a_no_com=float(energy.detach())/self.case.a,
            stationarity_residual_tensor=x.abs(),
            stationarity_components={name: x.abs() for name in ("kinetic", "direct", "fock")},
            stationarity_quadratic_terms={"total": x.square()},
            action_terms={name: energy / 3 for name in ("E_kinetic", "E_direct", "E_fock")},
            fields={name: field for name in trainer.SIGMA_FIELD_NAMES}, densities={}, diagnostics={},
            hamiltonians=h, kinetic_hamiltonians=h, direct_hamiltonians=h, fock_hamiltonians=h)


@pytest.fixture
def toy(monkeypatch):
    monkeypatch.setattr(trainer, "build_network", lambda backend, config: ToyNetwork())
    def inverse(blocks, h, shifts, **kwargs):
        assert kwargs["alignment_weight"] == kwargs["inverse_variation_weight"] == 0.
        x = blocks[0]["factors"].reshape(())
        return SimpleNamespace(loss=x*0, solve_count=1, tangent_residual=x.abs(),
                               minimum_branch_score=x*0+1, mean_branch_score=x*0+1,
                               linear_solve_residual=x*0)
    monkeypatch.setattr(trainer, "inverse_hamiltonian_constraint", inverse)
    monkeypatch.setattr(trainer, "positive_energy_projectors", lambda *args: SimpleNamespace(
        projectors={"n_kappa_-1": torch.ones((1, 1), dtype=torch.float64)},
        max_newton_iterations=0, max_trace_error=0.))
    monkeypatch.setattr(trainer, "dirac_sea_weight", lambda *args: 0.)
    return ToyBackend


def config(**kwargs):
    return replace(trainer.RHFTrainingConfig(epochs=8, learning_rate=.1,
        convergence_sigma_kev=1.e-10, convergence_window=2, convergence_patience=2,
        sigma_lr_patience=3, checkpoint_every=2, print_every=100,
        energy_phase_epochs=0), **kwargs)


def test_resume_preserves_updates_windows_scheduler_and_state(toy, tmp_path):
    full_backend = toy()
    full_net, _ = trainer.train_rhf(full_backend, config(), tmp_path/'full')
    trainer.train_rhf(toy(), config(epochs=3), tmp_path/'split')
    resumed_net, _ = trainer.train_rhf(toy(), config(resume=True), tmp_path/'split')
    assert torch.equal(full_net.x, resumed_net.x)
    full = torch.load(tmp_path/'full/training_checkpoint.pt', weights_only=False)
    split = torch.load(tmp_path/'split/training_checkpoint.pt', weights_only=False)
    assert full['sigma_tracker'] == split['sigma_tracker']
    assert full['sigma_stale'] == split['sigma_stale']
    assert full['optimizer_state']['param_groups'] == split['optimizer_state']['param_groups']
    assert [r['epoch'] for r in split['history']] == list(range(9))
    for a,b in zip(full['history'], split['history']):
        for key in ('energy_per_a_no_com_mev','sigma_window_change_kev','sigma_convergence_streak','learning_rate'):
            assert a[key] == b[key]
    assert not any(full_backend.create_graph_flags)


def test_sigma_stop_exports_last_not_earlier_lower_energy(toy, tmp_path):
    # Adam overshoots: epoch 0 is lower energy than the stopping epoch 1.
    cfg = config(learning_rate=1., convergence_sigma_kev=2000.,
                 convergence_window=1, convergence_patience=1)
    net, result = trainer.train_rhf(toy(), cfg, tmp_path)
    ckpt = torch.load(tmp_path/'training_checkpoint.pt', weights_only=False)
    final = torch.load(tmp_path/'best_checkpoint.pt', weights_only=False)
    summary = json.loads((tmp_path/'summary.json').read_text())
    assert ckpt['next_epoch'] == summary['exported_epoch'] == 1
    assert summary['convergence']['converged']
    assert summary['termination_status'] == 'sigma_converged'
    assert result.energy_per_a_no_com > ckpt['history'][0]['energy_per_a_no_com_mev']
    assert torch.equal(net.x, ckpt['model_state']['x'])
    assert torch.equal(net.x, final['model_state']['x'])
    assert summary['energy_per_a_no_com_mev'] == ckpt['history'][-1]['energy_per_a_no_com_mev']
    # Field conversion is exactly 1 MeV difference = 1000 keV, excluding the
    # deliberately huge boundary entries.
    assert ckpt['history'][-1]['sigma_window_change_kev'] == pytest.approx(1000., rel=1e-6)
    assert summary['timing']['training_wall_seconds'] > 0
    assert summary['timing']['export_seconds'] > 0
    # Resuming already converged state adds neither an update nor an observation.
    again, _ = trainer.train_rhf(toy(), replace(cfg, resume=True), tmp_path)
    saved_again = torch.load(tmp_path/'training_checkpoint.pt', weights_only=False)
    assert torch.equal(again.x, net.x)
    assert len(saved_again['history']) == 2


def test_energy_phase_blocks_sigma_stop_then_resets_learning_rate(toy, tmp_path):
    cfg = config(learning_rate=1., convergence_sigma_kev=2000., convergence_window=1,
                 convergence_patience=1, energy_phase_epochs=4)
    trainer.train_rhf(toy(), cfg, tmp_path)
    ckpt = torch.load(tmp_path/'training_checkpoint.pt', weights_only=False)
    summary = json.loads((tmp_path/'summary.json').read_text())
    history = ckpt['history']
    # Converged Sigma windows in phase 1 do not stop; the first phase-2 epoch does.
    assert any(r['sigma_converged'] for r in history[:4])
    assert [r['lr_phase'] for r in history] == [1, 1, 1, 1, 2]
    assert summary['exported_epoch'] == 4 and summary['convergence']['converged']
    assert history[-1]['learning_rate'] == cfg.learning_rate


def test_total_energy_objective_scales_gradient_clip(toy, tmp_path):
    a = toy().case.a
    total = trainer.train_rhf(toy(), config(epochs=3), tmp_path/'total')[0]
    per_a = trainer.train_rhf(toy(), config(epochs=3, energy_objective='per_a'), tmp_path/'per_a')[0]
    # Adam is invariant to the factor A when the clip scales with it.
    assert torch.allclose(total.x, per_a.x, rtol=1e-6, atol=1e-9) or a == 1


def test_resume_missing_is_an_error(toy, tmp_path):
    with pytest.raises(FileNotFoundError, match='resume checkpoint'):
        trainer.train_rhf(toy(), config(resume=True), tmp_path)


def test_sigma_scheduler_ten_percent_improvement_and_lr_floor():
    parameter = torch.nn.Parameter(torch.tensor(1.))
    optimizer = torch.optim.Adam([parameter], lr=.1)
    cfg = config(sigma_lr_patience=2, min_lr=.04)
    best, stale = float('inf'), 0
    for change in (10., 9.5, 9.1):
        best, stale = trainer._sigma_learning_rate(optimizer, change, best, stale, cfg)
    assert optimizer.param_groups[0]['lr'] == .05
    for change in (9., 8.9):
        best, stale = trainer._sigma_learning_rate(optimizer, change, best, stale, cfg)
    assert optimizer.param_groups[0]['lr'] == .04
    assert trainer._sigma_learning_rate(optimizer, None, best, stale, cfg) == (best, stale)


@pytest.mark.parametrize('field_scale,expected_epoch', [(0.02, 3), (1., 5)])
def test_resume_threshold_change_uses_history_without_changing_old_flags(toy, tmp_path, field_scale, expected_epoch):
    class ScaledBackend(toy):
        def evaluate(self, *args, **kwargs):
            result = super().evaluate(*args, **kwargs)
            result.fields = {name: value*field_scale for name, value in result.fields.items()}
            return result
    old_config = config(epochs=3, convergence_sigma_kev=1.)
    trainer.train_rhf(ScaledBackend(), old_config, tmp_path)
    before = torch.load(tmp_path/'training_checkpoint.pt', weights_only=False)
    assert not before['history'][-1]['sigma_converged']
    trainer.train_rhf(ScaledBackend(), replace(old_config, epochs=5, resume=True,
                                             convergence_sigma_kev=10.), tmp_path)
    after = torch.load(tmp_path/'training_checkpoint.pt', weights_only=False)
    summary = json.loads((tmp_path/'summary.json').read_text())
    assert after['next_epoch'] == expected_epoch
    assert after['criterion_change']['previous_threshold_kev'] == 1.
    assert after['criterion_change']['threshold_kev'] == 10.
    assert after['criterion_change']['reconstruction_status'] == 'recomputed_from_history'
    for old, new in zip(before['history'], after['history']):
        for key in old:
            assert old[key] == new[key], key
    transition = after['history'][3]
    assert transition['sigma_threshold_kev'] == 1.
    assert transition['effective_sigma_threshold_kev'] == 10.
    if expected_epoch == 3:
        assert torch.equal(before['model_state']['x'], after['model_state']['x'])
        assert before['optimizer_state']['param_groups'] == after['optimizer_state']['param_groups']
        assert before['sigma_tracker']['interior_fields_mev'] == after['sigma_tracker']['interior_fields_mev']
        assert summary['convergence']['converged']
        assert transition['effective_sigma_convergence_streak'] == 2
        assert not transition['sigma_converged']
    else:
        assert not summary['convergence']['converged']
        assert after['history'][-1]['sigma_threshold_kev'] == 10.


def test_threshold_migration_missing_history_cannot_count_streak():
    previous = trainer.SigmaConvergenceTracker(1., 1, 2)
    for val in (0., .005, .01):
        previous.update(np.full((4,3), val))
    tracker = trainer.SigmaConvergenceTracker(10., 1, 2)
    history = [{'epoch':0, 'sigma_window_change_kev':None},
               {'epoch':1, 'sigma_window_change_kev':None},
               {'epoch':2, 'sigma_window_change_kev':5.}]
    change = trainer._restore_sigma_tracker(tracker, previous.state_dict(), history, 2, True)
    assert tracker.streak == 0
    assert change['reconstruction_status'] == 'missing_or_invalid_history'
    with pytest.raises(ValueError, match='only the Sigma threshold'):
        trainer._restore_sigma_tracker(trainer.SigmaConvergenceTracker(10., 2, 2),
                                       previous.state_dict(), history, 2, True)
