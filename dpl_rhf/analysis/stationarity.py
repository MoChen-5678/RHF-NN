"""Stationarity diagnostics and direct orbital relaxation of a saved RHF state.

Definitions (block b = (q, kappa); Q the occupied radial factors scaled by
sqrt(h); f the occupations; P = Q Q^T; all RMS values are over the matrix
elements of all blocks, the convention of the training diagnostic):

* h        assembled single-particle Hamiltonian h_kin + h_D + h_E;
* h_grad   energy gradient sym(dE/dP_b) / g_b from the discrete functional;
* Delta_b  h_grad - h  (boundary/origin quadrature difference);
* field residual        (I - P) h Q f   (occupied tangent part removed);
* energy residual       (Pi - P) h_grad Q f with the positive-energy
                        projector Pi of the field frozen;
* Delta residual        (I - P) Delta_b Q f.

No eigensolver is used except for the post-processing spectrum.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from dpl_rhf.rhf.backend import DensityMatrixRHFBackend
from dpl_rhf.rhf.density import nonlocal_density_from_block
from dpl_rhf.training.inverse_hamiltonian import positive_energy_projector


def block_name(block) -> str:
    species = "n" if float(block["species_sign"]) > 0.0 else "p"
    return f"{species}_kappa_{int(block['kappa']):+d}"


def load_state(backend: DensityMatrixRHFBackend, result_dir: Path | None = None,
               factors: dict[str, np.ndarray] | None = None) -> list[dict[str, torch.Tensor]]:
    """Occupied blocks of a saved state, in the network output format."""
    data = factors if factors is not None else dict(np.load(Path(result_dir) / "density_matrix_factors.npz"))
    specs = {(float(s.species_sign), int(s.kappa)): s for s in backend.block_specs}
    blocks = []
    index = 0
    while f"block_{index:02d}_kappa" in data:
        prefix = f"block_{index:02d}"
        sign = float(data[f"{prefix}_species_sign"])
        kappa = int(data[f"{prefix}_kappa"])
        spec = specs[(sign, kappa)]
        q = torch.as_tensor(data[f"{prefix}_factors"], dtype=torch.float64, device=backend.device)
        blocks.append({
            "species_sign": torch.tensor(sign, dtype=torch.float64, device=backend.device),
            "kappa": torch.tensor(kappa, dtype=torch.int64, device=backend.device),
            "degeneracy": torch.tensor(float(data[f"{prefix}_degeneracy"]), dtype=torch.float64, device=backend.device),
            "principals": torch.as_tensor(data[f"{prefix}_principals"], dtype=torch.int64, device=backend.device),
            "occupations": torch.as_tensor(data[f"{prefix}_occupations"], dtype=torch.float64, device=backend.device),
            "coefficients": q,
            "factors": q,
            "free_hamiltonian": spec.free_hamiltonian,
            "tail_energies_mev": spec.tail_energies_mev,
        })
        index += 1
    return blocks


def with_factors(blocks, factors: list[torch.Tensor]):
    return [{**b, "factors": q, "coefficients": q} for b, q in zip(blocks, factors)]


def energy_and_gradient(backend, blocks) -> tuple[float, dict[str, torch.Tensor]]:
    """Total energy and h_grad = sym(dE/dP_b)/g_b for every block."""
    nonlocal_blocks = [nonlocal_density_from_block(b, backend.functional.h) for b in blocks]
    energy = backend.functional.evaluate(blocks, nonlocal_blocks)
    projectors = [d.projector for d in nonlocal_blocks]
    gradients = torch.autograd.grad(energy.total, projectors)
    h_grad = {
        block_name(b): (0.5 * (g + g.T) / d.degeneracy).detach()
        for b, d, g in zip(blocks, nonlocal_blocks, gradients)
    }
    return float(energy.total.detach()), h_grad


def _rms(parts: list[torch.Tensor]) -> float:
    vector = torch.cat([p.reshape(-1) for p in parts])
    return float(torch.sqrt(torch.mean(vector.square())).cpu())


def _tangent_residual(operator: torch.Tensor, q: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    operator_q = (operator @ q) * f[None, :]
    return operator_q - q @ (0.5 * (q.T @ operator_q + operator_q.T @ q))


@dataclass
class StationarityReport:
    energy_total_mev: float
    energy_per_a_mev: float
    field_residual_rms_mev: float
    energy_residual_rms_mev: float
    delta_residual_rms_mev: float
    delta_max_abs_mev: float
    charge_radius_fm: float
    matter_radius_fm: float

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def positive_projectors(backend, hamiltonians: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    shifts = {"n": -backend.params.mass_n, "p": -backend.params.mass_p}
    return {name: positive_energy_projector(h, shifts[name[0]])[0] for name, h in hamiltonians.items()}


def diagnose(backend, blocks, projectors: dict[str, torch.Tensor] | None = None):
    """Residual triple for one state; returns (report, assembled h, h_grad, Pi)."""
    blocks = with_factors(blocks, [b["factors"].detach().clone().requires_grad_(True) for b in blocks])
    result = backend.evaluate(blocks, create_graph=False)
    h = {k: v.detach() for k, v in result.hamiltonians.items()}
    energy, h_grad = energy_and_gradient(backend, blocks)
    pi = projectors if projectors is not None else positive_projectors(backend, h)
    field, energy_res, delta_res, delta_max = [], [], [], 0.0
    for b in blocks:
        name = block_name(b)
        q = b["factors"].detach()
        f = b["occupations"]
        field.append(_tangent_residual(h[name], q, f))
        a = (h_grad[name] @ q) * f[None, :]
        energy_res.append(pi[name] @ a - q @ (q.T @ a))
        delta = h_grad[name] - h[name]
        delta_q = (delta @ q) * f[None, :]
        delta_res.append(delta_q - q @ (q.T @ delta_q))
        delta_max = max(delta_max, float(delta.abs().max().cpu()))
    report = StationarityReport(
        energy_total_mev=energy,
        energy_per_a_mev=energy / backend.case.a,
        field_residual_rms_mev=_rms(field),
        energy_residual_rms_mev=_rms(energy_res),
        delta_residual_rms_mev=_rms(delta_res),
        delta_max_abs_mev=delta_max,
        charge_radius_fm=result.diagnostics["charge_radius_no_com"],
        matter_radius_fm=result.diagnostics["rms_matter_no_com"],
    )
    return report, h, h_grad, pi


def _energy_only(backend, blocks) -> float:
    nonlocal_blocks = [nonlocal_density_from_block(b, backend.functional.h) for b in blocks]
    with torch.no_grad():
        return float(backend.functional.evaluate(blocks, nonlocal_blocks).total)


def _retract(q: torch.Tensor, step: torch.Tensor, pi: torch.Tensor) -> torch.Tensor:
    candidate = pi @ (q + step)
    out, r = torch.linalg.qr(candidate, mode="reduced")
    # Keep the column orientation of q (QR fixes it only up to signs).
    return out * torch.sign(torch.diagonal(r))[None, :]


def descent_step(backend, blocks, h_grad, pi, alpha: float):
    """Move along the normalized direction -(Pi - P) h_grad Q f by alpha."""
    directions = []
    for b in blocks:
        name = block_name(b)
        q = b["factors"].detach()
        a = (h_grad[name] @ q) * b["occupations"][None, :]
        directions.append(-(pi[name] @ a - q @ (q.T @ a)))
    norm = torch.sqrt(sum(torch.sum(d.square()) for d in directions))
    new = [_retract(b["factors"].detach(), alpha * d / norm, pi[block_name(b)])
           for b, d in zip(blocks, directions)]
    return with_factors(blocks, new)


def relax(backend, blocks, *, iterations: int, alpha0: float = 1.0e-4,
          tolerance_mev: float = 1.0e-7, log=None):
    """Direct orbital relaxation from a saved state (line search on the energy).

    The positive-energy projector is rebuilt from the current field before
    every step, as in training; the energy is the exact discrete functional.
    """
    history = []
    alpha = alpha0
    report, h, h_grad, pi = diagnose(backend, blocks)
    energy = report.energy_total_mev
    history.append({"iteration": 0, "alpha": 0.0, **report.as_dict()})
    if log:
        log(history[-1])
    for it in range(1, iterations + 1):
        accepted = False
        for _ in range(30):
            trial = descent_step(backend, blocks, h_grad, pi, alpha)
            trial_energy = _energy_only(backend, trial)
            if trial_energy < energy:
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break
        gain = energy - trial_energy
        blocks = trial
        report, h, h_grad, pi = diagnose(backend, blocks)
        energy = report.energy_total_mev
        history.append({"iteration": it, "alpha": alpha, "energy_gain_mev": gain, **report.as_dict()})
        if log:
            log(history[-1])
        alpha *= 1.5
        if gain < tolerance_mev:
            break
    return blocks, history


def block_spectra(backend, blocks, hamiltonians: dict[str, torch.Tensor]) -> list[dict]:
    """Occupied levels by the rotation-invariant occupied-space weight."""
    from dpl_rhf.cli.compare_rhf_core1204 import select_occupied_levels

    rows = []
    for b in blocks:
        name = block_name(b)
        q = b["factors"].detach().cpu().numpy()
        f = b["occupations"].detach().cpu().numpy()
        energies, weights, _, _ = select_occupied_levels(hamiltonians[name].cpu().numpy(), q, f)
        principals = np.sort(b["principals"].cpu().numpy()[f > 0])
        for principal, energy, weight in zip(principals, energies, weights):
            rows.append({"species": name[0], "kappa": int(b["kappa"]), "principal": int(principal),
                         "energy_mev": float(energy), "occupied_weight": float(weight)})
    return rows
