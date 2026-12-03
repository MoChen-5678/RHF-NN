from __future__ import annotations

from dataclasses import asdict, dataclass
import copy
from contextlib import nullcontext
from pathlib import Path
import time
import fcntl
import json
import math

import numpy as np
import torch

from dpl_rhf import __release_name__, __version__
from dpl_rhf.io.outputs import ensure_out, write_history, write_json
from dpl_rhf.models.density_matrix_net import DensityMatrixNet
from dpl_rhf.rhf.backend import DensityMatrixRHFBackend, DensityMatrixRHFResult
from dpl_rhf.rhf.disk_offload import SavedTensorDiskOffload, remove_stale_graph_directories
from dpl_rhf.training.field_convergence import SigmaConvergenceTracker, SIGMA_FIELD_NAMES
from dpl_rhf.training.inverse_hamiltonian import (
    dirac_sea_weight,
    inverse_hamiltonian_constraint,
    positive_energy_projectors,
)


@dataclass(frozen=True)
class RHFTrainingConfig:
    epochs: int = 10000
    hidden: int = 64
    depth: int = 3
    radial_basis_size: int = 16
    correction_scale: float = 1.0e-2
    learning_rate: float = 2.0e-3
    energy_weight: float = 2.0
    # "total" minimizes the total energy E (gradients A times those of E/A,
    # so the gradient clip is scaled by A); "per_a" is the former E/A objective.
    energy_objective: str = "total"
    stationarity_weight: float | None = 0.0
    grad_clip: float = 10.0
    print_every: int = 10
    seed: int = 20260809
    refresh_interval: int = 0
    inverse_weight: float = 10.0
    branch_floor: float = 0.5
    channel_balance_weight: float = 0.0
    channel_balance_epochs: int = 0
    checkpoint_every: int = 10
    resume: bool = False
    graph_offload: str = "none"
    graph_offload_dir: str = "/tmp/dpl-rhf-graph-cache"
    graph_offload_min_bytes: int = 1 << 20
    initial_checkpoint: str | None = None
    initial_dilation_factor: float = 1.0
    initial_uniform_dilation: float | None = None
    no_sea_projection: bool = True
    convergence_sigma_kev: float = 10.0
    convergence_window: int = 10
    convergence_patience: int = 20
    sigma_lr_patience: int = 100
    min_lr: float = 2.0e-5
    reset_lr: bool = False
    # RHFB two-phase learning-rate schedule.  Phase 1 (epochs below
    # energy_phase_epochs): halve the rate when the total energy has not
    # improved by energy_plateau_kev for 50 epochs.  Phase 2: restart from
    # learning_rate and halve on a stalled Sigma change; only phase 2 may stop
    # on Sigma convergence.  Both phases share the min_lr floor.
    energy_phase_epochs: int = 600
    energy_plateau_kev: float = 1.0
    # "network": SiLU network corrections; "direct": free radial-factor
    # corrections (non-neural control with the same projection, QR, energy
    # objective, schedule and stopping rule).
    parametrization: str = "network"
    mesh_spacing: float = 0.1
    box_radius: float = 20.0


def build_network(
    backend: DensityMatrixRHFBackend, config: RHFTrainingConfig
) -> DensityMatrixNet:
    if config.parametrization == "direct":
        from dpl_rhf.models.direct_factors import DirectFactorModel

        return DirectFactorModel(
            torch.as_tensor(backend.r, dtype=torch.float64, device=backend.device),
            backend.block_specs,
        ).to(backend.device)
    if config.parametrization != "network":
        raise ValueError(f"unknown parametrization {config.parametrization!r}")
    return DensityMatrixNet(
        torch.as_tensor(backend.r, dtype=torch.float64, device=backend.device),
        backend.block_specs,
        hidden=config.hidden,
        depth=config.depth,
        radial_basis_size=config.radial_basis_size,
        correction_scale=config.correction_scale,
    ).to(backend.device)


def _load_network_state(
    network: DensityMatrixNet, state: dict[str, torch.Tensor]
) -> None:
    incompatible = network.load_state_dict(state, strict=False)
    allowed_missing = {
        name
        for index in range(len(network.blocks))
        for name in (
            f"blocks.{index}.raw_dilation",
            f"blocks.{index}.dilation_tangent",
        )
    }
    unexpected = set(incompatible.unexpected_keys)
    missing = set(incompatible.missing_keys).difference(allowed_missing)
    if unexpected or missing:
        raise RuntimeError(
            f"incompatible RHF checkpoint: missing={sorted(missing)}, "
            f"unexpected={sorted(unexpected)}"
        )


def _scalar_terms(result: DensityMatrixRHFResult) -> dict[str, float]:
    return {
        name: float(value.detach().cpu())
        for name, value in result.action_terms.items()
        if value.numel() == 1
    }


def save_result(
    out: Path,
    backend: DensityMatrixRHFBackend,
    network: DensityMatrixNet,
    result: DensityMatrixRHFResult,
    config: RHFTrainingConfig,
    history: list[dict[str, float]],
    convergence: dict | None = None,
    timing: dict | None = None,
) -> None:
    arrays: dict[str, np.ndarray] = {"r": backend.r}
    arrays.update(
        {name: value.detach().cpu().numpy() for name, value in result.densities.items()}
    )
    arrays.update(
        {name: value.detach().cpu().numpy() for name, value in result.fields.items()}
    )
    np.savez_compressed(out / "local_observables.npz", **arrays)
    np.savez(
        out / "nonlocal_hamiltonians.npz",
        **{
            f"h_total_{name}": value.detach().cpu().numpy()
            for name, value in result.hamiltonians.items()
        },
        **{
            f"h_kinetic_{name}": value.detach().cpu().numpy()
            for name, value in result.kinetic_hamiltonians.items()
        },
        **{
            f"h_direct_{name}": value.detach().cpu().numpy()
            for name, value in result.direct_hamiltonians.items()
        },
        **{
            f"h_fock_{name}": value.detach().cpu().numpy()
            for name, value in result.fock_hamiltonians.items()
        },
    )
    factor_arrays: dict[str, np.ndarray] = {"r": backend.r}
    for index, block in enumerate(result.blocks):
        prefix = f"block_{index:02d}"
        factor_arrays[f"{prefix}_species_sign"] = np.asarray(
            float(block["species_sign"])
        )
        factor_arrays[f"{prefix}_kappa"] = np.asarray(int(block["kappa"]))
        factor_arrays[f"{prefix}_degeneracy"] = np.asarray(
            float(block["degeneracy"])
        )
        for name in ("principals", "occupations", "factors"):
            factor_arrays[f"{prefix}_{name}"] = block[name].detach().cpu().numpy()
    np.savez_compressed(out / "density_matrix_factors.npz", **factor_arrays)
    summary = {
        "release_name": __release_name__,
        "version": __version__,
        "solver": "orbital-factor-energy-rhf",
        "selection_metric": "physical_energy_total",
        "exported_state": "last_evaluated",
        "exported_epoch": int(history[-1]["epoch"]) if history else None,
        "termination_status": "sigma_converged" if convergence and convergence["converged"] else "epoch_limit",
        "convergence": convergence,
        "timing": timing,
        "stationary_solution_verified": False,
        "ground_state_verified": False,
        "functional": backend.params.model,
        "nucleus": {"z": backend.case.z, "n": backend.case.n, "a": backend.case.a},
        "energy_total_no_com_mev": result.energy_total_no_com,
        "energy_per_a_no_com_mev": result.energy_per_a_no_com,
        "energy_terms_mev": _scalar_terms(result),
        "diagnostics": result.diagnostics,
        "solver_counts": {
            "eigensolve_count": (
                backend.initialization_block_diagonalizations
                + backend.refresh_block_diagonalizations
            ),
            "refresh_count": backend.refresh_phases,
            "training_dirac_solves": backend.training_dirac_solves,
            "inverse_hamiltonian_linear_solves": int(
                history[-1].get("inverse_hamiltonian_linear_solves", 0)
                if history else 0
            ),
        },
        "training_config": asdict(config),
        "physics": {
            "direct_channels": (
                ["sigma", "omega", "rho-vector", "rho-tensor", "rho-vector-tensor", "coulomb"]
                if backend.params.model == "PKA1"
                else ["sigma", "omega", "rho-vector", "coulomb"]
            ),
            "fock_channels": (
                ["sigma", "omega-time-space", "rho-time-space", "rho-tensor-time-space", "rho-vector-tensor", "pion-pv", "coulomb-time-space"]
                if backend.params.model == "PKA1"
                else ["sigma", "omega-time-space", "rho-time-space", "coulomb-time-space"]
            ),
            "density_dependence_in_autograd": True,
            "fock_rearrangement_definition": (
                "explicit channel contractions from RHF-e and Core Meanfield:Rearrange"
            ),
            "hamiltonian_definition": (
                "RHF-e Eqs. (3.392)-(3.394): h_kin + h_D(local, including "
                "density-dependent rearrangement) + h_E(nonlocal exchange)"
            ),
            "first_forward_complete_channel_gradient_audit": (
                backend.initial_channel_gradient_norms
                if backend.params.model == "PKA1"
                else {}
            ),
            "training_dirac_solves": 0,
            "initialization_block_diagonalizations": backend.initialization_block_diagonalizations,
            "spectral_refresh_phases": backend.refresh_phases,
            "refresh_block_diagonalizations": backend.refresh_block_diagonalizations,
            "center_of_mass_correction": False,
            "energy_weight": config.energy_weight,
            "stationarity_weight": config.stationarity_weight,
            "inverse_hamiltonian_weight": config.inverse_weight,
            "inverse_alignment_weight": 0.0,
            "inverse_variation_weight": 0.0,
            "initial_checkpoint": config.initial_checkpoint,
            "initial_dilation_factor": config.initial_dilation_factor,
            "initial_uniform_dilation": config.initial_uniform_dilation,
            "no_sea_projection": config.no_sea_projection,
        },
    }
    write_json(out / "summary.json", summary)
    write_history(out / "history.csv", history)
    torch.save(
        {
            "model_state": network.state_dict(),
            "positive_projectors": network.positive_projectors,
            "exported_state": "last_evaluated",
            "epoch": int(history[-1]["epoch"]) if history else None,
            "convergence": convergence,
            "config": asdict(config),
            "case": {
                "model": backend.case.model,
                "z": backend.case.z,
                "n": backend.case.n,
                "a": backend.case.a,
            },
        },
        out / "best_checkpoint.pt",
    )


def _no_sea_shifts(backend: DensityMatrixRHFBackend) -> dict[str, float]:
    # The Hamiltonian already subtracts the rest mass, so W=-M lies between
    # the bound positive-energy states and the Dirac sea.
    return {"n": -backend.params.mass_n, "p": -backend.params.mass_p}


def _current_positive_projectors(
    backend: DensityMatrixRHFBackend, network: DensityMatrixNet, offload: bool
) -> dict[str, torch.Tensor]:
    context = (
        torch.autograd.graph.save_on_cpu(pin_memory=False) if offload else nullcontext()
    )
    with context:
        result = backend.evaluate(network(), create_graph=False)
    return positive_energy_projectors(
        result.hamiltonians, _no_sea_shifts(backend)
    ).projectors


def _sigma_fields_mev(backend, result) -> np.ndarray:
    # Backend fields are fm^-1. The tracker excludes boundary nodes itself.
    return np.stack([result.fields[name].detach().cpu().numpy()
                     for name in SIGMA_FIELD_NAMES]) * backend.params.hbar_c


def _synchronize(backend) -> None:
    if backend.device.type == "cuda":
        torch.cuda.synchronize(backend.device)


def _sigma_learning_rate(optimizer, change, best, stale, config):
    if change is None or config.sigma_lr_patience <= 0:
        return best, stale
    if change < 0.9 * best:
        return change, 0
    stale += 1
    if stale >= config.sigma_lr_patience:
        for group in optimizer.param_groups:
            group["lr"] = max(0.5 * group["lr"], config.min_lr)
        return change, 0
    return best, stale


def _restore_sigma_tracker(tracker, state, history, epoch, evaluated_state):
    """Allow a threshold-only change, preserving fields and historical flags."""
    previous = SigmaConvergenceTracker.from_state_dict(state)
    if previous.window != tracker.window or previous.patience != tracker.patience:
        raise ValueError("resume may change only the Sigma threshold, not window or patience")
    if previous.threshold_kev == tracker.threshold_kev:
        tracker.load_state_dict(state)
        return None
    updated = copy.deepcopy(state)
    updated["config"] = tracker.config
    streak = 0
    status = "insufficient_history"
    # The ring's updates count bounds how many saved observations use this window.
    eligible = max(0, previous.updates - tracker.window)
    if evaluated_state and len(history) >= previous.updates and history:
        try:
            if float(history[-1]["epoch"]) != epoch:
                raise ValueError("checkpoint epoch does not match final history observation")
            suffix = history[-eligible:] if eligible else []
            if any(float(row["epoch"]) != epoch-len(suffix)+1+i
                   for i, row in enumerate(suffix)):
                raise ValueError("noncontiguous Sigma observation history")
            changes = [float(row["sigma_window_change_kev"]) for row in suffix]
            if any(not math.isfinite(change) or change < 0. for change in changes):
                raise ValueError("invalid Sigma window change")
            for change in reversed(changes):
                if change >= tracker.threshold_kev:
                    break
                streak += 1
            status = "recomputed_from_history"
        except (KeyError, TypeError, ValueError, OverflowError):
            streak = 0
            status = "missing_or_invalid_history"
    # Independently check the latest window against the preserved field ring.
    if streak:
        ring = updated["interior_fields_mev"]
        actual = 1000.0 * float(np.max(np.abs(np.asarray(ring[-1])-np.asarray(ring[0]))))
        recorded = float(history[-1]["sigma_window_change_kev"])
        if not math.isclose(actual, recorded, rel_tol=1.e-9, abs_tol=1.e-9):
            streak, status = 0, "history_ring_mismatch"
    updated["streak"] = streak
    tracker.load_state_dict(updated)
    return {"epoch": epoch, "previous_threshold_kev": previous.threshold_kev,
            "threshold_kev": tracker.threshold_kev, "window_epochs": tracker.window,
            "consecutive_epochs_required": tracker.patience,
            "effective_streak": streak, "reconstruction_status": status,
            "historical_flags_preserved": True}


def train_rhf(
    backend: DensityMatrixRHFBackend,
    config: RHFTrainingConfig,
    out_dir: str | Path,
) -> tuple[DensityMatrixNet, DensityMatrixRHFResult]:
    if config.epochs < 0:
        raise ValueError("epochs must be non-negative")
    if config.refresh_interval != 0:
        raise ValueError("the no-refresh solver requires refresh_interval=0")
    if not math.isfinite(config.learning_rate) or not 0 < config.min_lr <= config.learning_rate:
        raise ValueError("require 0 < min_lr <= learning_rate")
    if config.sigma_lr_patience < 0:
        raise ValueError("sigma_lr_patience must be nonnegative")
    if config.energy_objective not in ("total", "per_a"):
        raise ValueError(f"unknown energy objective {config.energy_objective!r}")
    if config.energy_phase_epochs < 0:
        raise ValueError("energy_phase_epochs must be nonnegative")
    energy_scale = backend.case.a if config.energy_objective == "total" else 1.0
    tracker = SigmaConvergenceTracker(config.convergence_sigma_kev,
                                      config.convergence_window, config.convergence_patience)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    out = ensure_out(out_dir)
    lock_file = (out / ".training.lock").open("w")
    try:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError(f"another RHF training process is writing {out}") from exc
    network = build_network(backend, config)
    if config.initial_checkpoint is not None and not config.resume:
        initial = torch.load(
            config.initial_checkpoint, map_location=backend.device, weights_only=False
        )
        _load_network_state(network, initial["model_state"])
        with torch.no_grad():
            for block in network.blocks:
                block.raw_dilation.mul_(config.initial_dilation_factor)
    if config.initial_uniform_dilation is not None and not config.resume:
        with torch.no_grad():
            for block in network.blocks:
                block.raw_dilation.fill_(config.initial_uniform_dilation)
    optimizer = torch.optim.Adam(
        network.parameters(), lr=config.learning_rate, weight_decay=0.0
    )
    # Absolute threshold: a relative one is inverted for a negative energy.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=50,
        threshold=1.0e-3 * config.energy_plateau_kev, threshold_mode="abs",
        min_lr=config.min_lr,
    )
    history: list[dict[str, float]] = []
    best_monitor = float("inf")
    best_state = copy.deepcopy(network.state_dict())
    best_projectors: dict[str, torch.Tensor] | None = None
    stationarity_reference: float | None = None
    energy_reference: float | None = None
    effective_stationarity_weight = config.stationarity_weight
    _synchronize(backend)
    start = time.perf_counter()
    wall_offset = 0.0
    best_sigma_change, sigma_stale = float("inf"), 0
    resume_observed = False
    criterion_change = None
    resume_recompute_seconds = 0.0
    start_epoch = 0
    inverse_linear_solves = 0
    training_checkpoint = out / "training_checkpoint.pt"
    backend.functional.recompute_fock = config.graph_offload == "recompute"
    if config.graph_offload == "disk":
        removed = remove_stale_graph_directories(config.graph_offload_dir)
        if removed:
            print(f"removed {removed} stale RHF graph-cache directories", flush=True)
    if config.resume and not training_checkpoint.exists():
        raise FileNotFoundError(f"resume checkpoint does not exist: {training_checkpoint}")
    if config.resume:
        saved = torch.load(
            training_checkpoint, map_location=backend.device, weights_only=False
        )
        _load_network_state(network, saved["model_state"])
        try:
            optimizer.load_state_dict(saved["optimizer_state"])
            scheduler.load_state_dict(saved["scheduler_state"])
        except ValueError:
            # Checkpoints before the analytic dilation direction have fewer
            # parameters. The physical state is migrated exactly; only Adam's
            # historical moments are restarted for the enlarged model.
            pass
        history = saved["history"]
        best_monitor = float(saved["best_monitor"])
        best_state = saved["best_state"]
        stationarity_reference = saved["stationarity_reference"]
        energy_reference = saved.get("energy_reference")
        effective_stationarity_weight = saved["effective_stationarity_weight"]
        start_epoch = int(saved["next_epoch"])
        inverse_linear_solves = int(saved.get("inverse_linear_solves", 0))
        wall_offset = float(saved.get("training_wall_seconds", 0.0))
        resume_observed = bool(saved.get("evaluated_state", False))
        criterion_change = saved.get("criterion_change")
        if saved.get("sigma_tracker") is not None:
            changed = _restore_sigma_tracker(tracker, saved["sigma_tracker"], history,
                                              start_epoch, resume_observed)
            if changed is not None:
                criterion_change = changed
        best_sigma_change = float(saved.get("best_sigma_change", float("inf")))
        sigma_stale = int(saved.get("sigma_stale", 0))
        if config.reset_lr:
            for group in optimizer.param_groups:
                group["lr"] = config.learning_rate
            best_sigma_change, sigma_stale = float("inf"), 0
        if start_epoch > config.epochs:
            raise ValueError("epoch safety cap precedes the checkpoint epoch")
        if config.no_sea_projection and saved.get("positive_projectors") is not None:
            network.set_positive_projectors(saved["positive_projectors"])
            best_projectors = saved.get("best_projectors")
        backend.refresh_phases = int(saved.get("refresh_phases", 0))
        backend.refresh_block_diagonalizations = int(
            saved.get("refresh_block_diagonalizations", 0)
        )
        previous_objective = saved.get("objective_weights")
        current_objective = {
            "energy_weight": config.energy_weight,
            "stationarity_weight": config.stationarity_weight,
            "inverse_weight": config.inverse_weight,
            "branch_floor": config.branch_floor,
            "channel_balance_weight": config.channel_balance_weight,
            "channel_balance_epochs": config.channel_balance_epochs,
            "no_sea_projection": config.no_sea_projection,
            "energy_objective": config.energy_objective,
            "inverse_alignment_weight": 0.0,
            "inverse_variation_weight": 0.0,
        }
        if previous_objective != current_objective:
            # Selection objectives from different continuation stages are not
            # numerically comparable. Continue from the latest state, but
            # establish a fresh variational-best checkpoint for this stage.
            best_monitor = float("inf")
            best_state = copy.deepcopy(network.state_dict())
            best_projectors = network.positive_projectors
            stationarity_reference = None
            energy_reference = None
            tracker = SigmaConvergenceTracker(config.convergence_sigma_kev,
                                              config.convergence_window, config.convergence_patience)
            best_sigma_change, sigma_stale = float("inf"), 0
            if resume_observed:
                raise ValueError("cannot change objective while resuming an evaluated checkpoint; use initial_checkpoint")
        print(f"resuming RHF training at epoch {start_epoch}", flush=True)

    if config.no_sea_projection and network.positive_projectors is None:
        # The first projector comes from the analytic initial density; each
        # later epoch uses the Hamiltonian of the preceding density, as in
        # the no-sea approximation of a self-consistent iteration.
        network.set_positive_projectors(
            _current_positive_projectors(
                backend,
                network,
                backend.device.type == "cuda"
                and backend.case.a >= 48
                and config.graph_offload in {"memory", "cpu"},
            )
        )
    if best_projectors is None:
        best_projectors = network.positive_projectors

    _synchronize(backend)
    initialization_seconds = time.perf_counter() - start
    epoch_start = time.perf_counter()

    def checkpoint(epoch):
        # Always save the evaluated state, not a post-update state ahead of history.
        payload = {
            "format": "rhf-orbital-sigma-v1", "evaluated_state": True,
            "next_epoch": epoch, "model_state": network.state_dict(),
            "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
            "history": history, "best_monitor": best_monitor, "best_state": best_state,
            "stationarity_reference": stationarity_reference, "energy_reference": energy_reference,
            "effective_stationarity_weight": effective_stationarity_weight,
            "refresh_phases": backend.refresh_phases,
            "refresh_block_diagonalizations": backend.refresh_block_diagonalizations,
            "objective_weights": {key: getattr(config, key) for key in (
                "energy_weight", "stationarity_weight", "inverse_weight", "branch_floor",
                "channel_balance_weight", "channel_balance_epochs", "no_sea_projection",
                "energy_objective")},
            "positive_projectors": network.positive_projectors, "best_projectors": best_projectors,
            "sigma_tracker": tracker.state_dict(), "criterion_change": criterion_change,
            "best_sigma_change": best_sigma_change,
            "sigma_stale": sigma_stale, "inverse_linear_solves": inverse_linear_solves,
            "training_wall_seconds": wall_offset + time.perf_counter() - start,
            "config": asdict(config),
            "case": {"model": backend.case.model, "z": backend.case.z, "n": backend.case.n, "a": backend.case.a},
        }
        payload["objective_weights"].update(inverse_alignment_weight=0.0, inverse_variation_weight=0.0)
        temporary = training_checkpoint.with_suffix(".pt.tmp")
        torch.save(payload, temporary)
        temporary.replace(training_checkpoint)

    for epoch in range(start_epoch, config.epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        epoch_projectors = network.positive_projectors
        # The batched Fock graph of Pb208 fits on one device.  Offloading
        # (save_on_cpu/disk) only changes storage placement, never the exact
        # gradient, and remains available for small-memory cards.  Do not pin
        # this graph: heavy PKA1 can lock enough host pages to stall a server.
        offload = (
            backend.device.type == "cuda"
            and backend.case.a >= 48
            and config.graph_offload != "none"
        )
        disk_offload: SavedTensorDiskOffload | None = None
        if offload and config.graph_offload == "disk":
            disk_offload = SavedTensorDiskOffload(
                config.graph_offload_dir,
                min_bytes=config.graph_offload_min_bytes,
            )
            saved_tensor_context = disk_offload
        elif offload and config.graph_offload in {"memory", "cpu"}:
            saved_tensor_context = torch.autograd.graph.save_on_cpu(pin_memory=False)
        else:
            saved_tensor_context = nullcontext()
        try:
            with saved_tensor_context:
                result = backend.evaluate(
                    network(),
                    create_graph=(effective_stationarity_weight is None or effective_stationarity_weight != 0.0),
                )
                inverse = inverse_hamiltonian_constraint(
                    result.blocks,
                    result.hamiltonians,
                    _no_sea_shifts(backend),
                    branch_floor=config.branch_floor,
                    alignment_weight=0.0, inverse_variation_weight=0.0,
                )
                inverse_linear_solves += inverse.solve_count
                energy_objective = result.energy_total_tensor * (energy_scale / backend.case.a)
                # Expanded exactly as ||R_kin + R_D + R_E||^2 so the kinetic,
                # Hartree and Fock Hamiltonians all remain explicit in the
                # backward graph, including their physical interference.
                stationarity_square = sum(
                    result.stationarity_quadratic_terms.values(),
                    torch.zeros_like(result.stationarity_residual_tensor),
                )
            parameters = [
                parameter for parameter in network.parameters() if parameter.requires_grad
            ]
            channel_energies = {
                "kinetic": result.action_terms["E_kinetic"] / backend.case.a,
                "direct": result.action_terms["E_direct"] / backend.case.a,
                "fock": result.action_terms["E_fock"] / backend.case.a,
            }
            stage_epoch = epoch - start_epoch
            if config.channel_balance_epochs > 0:
                channel_balance_scale = config.channel_balance_weight * max(
                    0.0, 1.0 - stage_epoch / config.channel_balance_epochs
                )
            else:
                channel_balance_scale = 0.0
            channel_gradient_norms: dict[str, torch.Tensor] = {}
            balanced_channel_energy = torch.zeros_like(energy_objective)
            if channel_balance_scale > 0.0:
                for name, channel_energy in channel_energies.items():
                    gradients = torch.autograd.grad(
                        channel_energy,
                        parameters,
                        retain_graph=True,
                        allow_unused=True,
                    )
                    norm = torch.sqrt(
                        sum(
                            torch.sum(gradient.square())
                            for gradient in gradients
                            if gradient is not None
                        )
                    ).clamp_min(1.0e-14)
                    channel_gradient_norms[name] = norm.detach()
                    balanced_channel_energy = (
                        balanced_channel_energy + channel_energy / norm.detach()
                    )
            if effective_stationarity_weight is None:
                energy_gradients = torch.autograd.grad(
                    energy_objective, parameters, retain_graph=True, allow_unused=True
                )
                stationarity_gradients = torch.autograd.grad(
                    stationarity_square, parameters, retain_graph=True, allow_unused=True
                )
                energy_norm = torch.sqrt(
                    sum(torch.sum(g.square()) for g in energy_gradients if g is not None)
                )
                stationarity_norm = torch.sqrt(
                    sum(torch.sum(g.square()) for g in stationarity_gradients if g is not None)
                )
                effective_stationarity_weight = float(
                    (
                        config.energy_weight
                        * energy_norm
                        / stationarity_norm.clamp_min(1.0e-14)
                    ).detach().cpu()
                )
            loss = (
                config.energy_weight * energy_objective
                + (effective_stationarity_weight * stationarity_square
                   if effective_stationarity_weight != 0.0 else 0.0)
                + config.inverse_weight * inverse.loss
                + channel_balance_scale * balanced_channel_energy
            )
            no_sea = positive_energy_projectors(
                result.hamiltonians, _no_sea_shifts(backend)
            )
            # Sea weight of the occupied space measured against the mean field
            # it generates; nonzero only through the one-epoch projector lag.
            sea_weight = dirac_sea_weight(result.blocks, no_sea.projectors)
            stationarity = float(result.stationarity_residual_tensor.detach().cpu())
            if stationarity_reference is None:
                stationarity_reference = max(stationarity, 1.0e-14)
            if energy_reference is None:
                energy_reference = result.energy_per_a_no_com
            normalized_stationarity = stationarity / stationarity_reference
            row = {
                "epoch": epoch,
                "loss": float(loss.detach().cpu()),
                "energy_total_no_com_mev": result.energy_total_no_com,
                "energy_per_a_no_com_mev": result.energy_per_a_no_com,
                "stationarity_rms_mev": stationarity,
                "kinetic_residual_rms_mev": float(
                    result.stationarity_components["kinetic"].detach().cpu()
                ),
                "direct_residual_rms_mev": float(
                    result.stationarity_components["direct"].detach().cpu()
                ),
                "fock_residual_rms_mev": float(
                    result.stationarity_components["fock"].detach().cpu()
                ),
                **{
                    f"stationarity_{name}_mev2": float(value.detach().cpu())
                    for name, value in result.stationarity_quadratic_terms.items()
                },
                "normalized_stationarity": normalized_stationarity,
                "stationarity_weight_mev_inverse": effective_stationarity_weight,
                "energy_weight": config.energy_weight,
                "channel_balance_scale": channel_balance_scale,
                **{
                    f"{name}_network_gradient_norm": float(norm.cpu())
                    for name, norm in channel_gradient_norms.items()
                },
                "inverse_tangent_residual": float(inverse.tangent_residual.detach().cpu()),
                "minimum_branch_score": float(inverse.minimum_branch_score.detach().cpu()),
                "mean_branch_score": float(inverse.mean_branch_score.detach().cpu()),
                "linear_solve_residual": float(inverse.linear_solve_residual.detach().cpu()),
                "dirac_sea_weight": sea_weight,
                "no_sea_projection": float(epoch_projectors is not None),
                "no_sea_newton_iterations": no_sea.max_newton_iterations,
                "no_sea_trace_error": no_sea.max_trace_error,
                "inverse_hamiltonian_linear_solves": inverse_linear_solves,
                "eigensolve_count": (
                    backend.initialization_block_diagonalizations
                    + backend.refresh_block_diagonalizations
                ),
                "refresh_count": backend.refresh_phases,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "elapsed_seconds": wall_offset + time.perf_counter() - start,
            }
            # Residuals remain diagnostics; model selection follows physical energy.
            monitor = row["energy_total_no_com_mev"]
            row["selection_objective"] = monitor
            row["energy_reference_mev_per_a"] = energy_reference
            in_energy_phase = epoch < config.energy_phase_epochs
            row["lr_phase"] = 1 if in_energy_phase else 2
            repeated = resume_observed and epoch == start_epoch
            if repeated:
                if not history or int(history[-1]["epoch"]) != epoch:
                    raise ValueError("evaluated resume checkpoint disagrees with history")
                row = history[-1]
                _synchronize(backend)
                resume_recompute_seconds = time.perf_counter() - epoch_start
            else:
                row.update(tracker.update(_sigma_fields_mev(backend, result)))
                row["sigma_threshold_kev"] = tracker.threshold_kev
                row["sigma_converged_streak"] = tracker.streak
                previous_energy = history[-1]["energy_total_no_com_mev"] if history else None
                row["energy_step_change_kev"] = (1000.0 * abs(result.energy_total_no_com - previous_energy)
                                                  if previous_energy is not None else None)
                if epoch == config.energy_phase_epochs and epoch > 0:
                    # Phase 2 restarts from the configured rate, as RHFB --reset-lr.
                    for group in optimizer.param_groups:
                        group["lr"] = config.learning_rate
                    best_sigma_change, sigma_stale = float("inf"), 0
                if not in_energy_phase:
                    best_sigma_change, sigma_stale = _sigma_learning_rate(
                        optimizer, row["sigma_window_change_kev"], best_sigma_change, sigma_stale, config)
                row["learning_rate"] = optimizer.param_groups[0]["lr"]
                _synchronize(backend)
                row["seconds"] = time.perf_counter() - epoch_start
                row["elapsed_seconds"] = wall_offset + time.perf_counter() - start
                history.append(row)
                if monitor < best_monitor and np.isfinite(monitor):
                    best_monitor = monitor
                    best_state = copy.deepcopy(network.state_dict())
                    best_projectors = epoch_projectors
            if criterion_change is not None and epoch == criterion_change["epoch"]:
                # Add the new interpretation; retain original recorded criterion flags.
                row["effective_sigma_threshold_kev"] = tracker.threshold_kev
                row["effective_sigma_convergence_streak"] = tracker.streak
                row["effective_sigma_converged"] = tracker.converged
                row["sigma_criterion_changed_from_kev"] = criterion_change["previous_threshold_kev"]
            converged = tracker.converged and not in_energy_phase
            stopping = converged or epoch == config.epochs
            if epoch % max(config.print_every, 1) == 0 or stopping:
                change = row.get("sigma_window_change_kev")
                sigma_text = "pending" if change is None else f"{change:.6f}"
                print(f"epoch={epoch:5d} E={row['energy_total_no_com_mev']: .6f} "
                      f"E/A={row['energy_per_a_no_com_mev']: .8f} "
                      f"stationarity={row['stationarity_rms_mev']:.3e} MeV "
                      f"dSigma={sigma_text} keV streak={tracker.streak} "
                      f"lr={optimizer.param_groups[0]['lr']:.3e}", flush=True)
                write_history(out / "history.csv", history)
            if stopping or (config.checkpoint_every > 0 and epoch % config.checkpoint_every == 0):
                checkpoint(epoch)
            if stopping:
                break
            # The next row measures this update plus the resulting state evaluation.
            _synchronize(backend)
            epoch_start = time.perf_counter()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), config.grad_clip * energy_scale)
            if in_energy_phase:
                scheduler.step(monitor)
            optimizer.step()
            if config.no_sea_projection:
                network.set_positive_projectors(no_sea.projectors)
        finally:
            if disk_offload is not None:
                written_gib = disk_offload.bytes_written / 1024**3
                read_gib = disk_offload.bytes_read / 1024**3
                disk_offload.cleanup()
                if epoch % max(config.print_every, 1) == 0:
                    print(
                        f"graph_disk_cache epoch={epoch} wrote={written_gib:.2f} GiB "
                        f"read={read_gib:.2f} GiB",
                        flush=True,
                    )
        # Sigma plateau scheduling was applied once when observing this state.
        # Recomputed resume observations never advance its counter a second time.

    _synchronize(backend)
    training_wall_seconds = wall_offset + time.perf_counter() - start
    final_result = result  # Exact last state whose Sigma window was measured.
    convergence = {
        "criterion": "maximum local Sigma +/- change over n,p and interior nodes",
        "scope": "iteration_stability_not_reference_error_or_stationarity",
        "threshold_kev": config.convergence_sigma_kev,
        "criterion_change": criterion_change,
        "window_epochs": config.convergence_window,
        "consecutive_epochs_required": config.convergence_patience,
        "converged": tracker.converged and int(history[-1]["epoch"]) >= config.energy_phase_epochs,
        "final_change_kev": history[-1].get("sigma_window_change_kev"),
        "consecutive_epochs": tracker.streak,
        "epochs_completed": int(history[-1]["epoch"]),
        "sigma_lr_patience": config.sigma_lr_patience,
        "energy_objective": config.energy_objective,
        "lr_schedule": {"initial_learning_rate": config.learning_rate,
                        "energy_phase_epochs": config.energy_phase_epochs,
                        "energy_plateau_kev": config.energy_plateau_kev,
                        "energy_plateau_patience": 50, "min_lr": config.min_lr},
        "final_learning_rate": optimizer.param_groups[0]["lr"],
    }
    timing = {"training_wall_seconds": training_wall_seconds,
              "initialization_seconds_this_session": initialization_seconds,
              "resume_recompute_seconds_this_session": resume_recompute_seconds,
              "recorded_state_seconds": sum(float(row.get("seconds", 0.)) for row in history),
              "state_seconds_scope": "initial forward at epoch 0; previous optimizer update plus current evaluation thereafter; excludes checkpoint IO",
              "wall_scope": "accumulated active process time including initialization and checkpoint IO; excludes pauses and final export"}
    export_start = time.perf_counter()
    save_result(out, backend, network, final_result, config, history, convergence, timing)
    _synchronize(backend)
    timing["export_seconds"] = time.perf_counter() - export_start
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["timing"] = timing
    write_json(summary_path, summary)
    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
    lock_file.close()
    return network, final_result
