#!/usr/bin/env python3
"""Mesh-spacing study of the quadrature correction Delta_b = h_grad - h.

A saved state is interpolated (cubic spline in r, Lowdin re-orthonormalized)
onto meshes of different spacing in the same box with the same boundary
prescription, so the same physical state is compared on every mesh.  Reports
max|Delta_b|, ||(I-P) Delta_b Q|| (Frobenius per occupied orbital, which is
mesh-independent for a converged operator, and the matrix-element RMS), then
relaxes the orbitals directly on each mesh and compares E/A and the neutron
1p1/2 - 1p3/2 splitting.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicSpline

from dpl_rhf.analysis import stationarity as S
from dpl_rhf.backends.base import NucleusCase
from dpl_rhf.rhf.backend import DensityMatrixRHFBackend


def interpolate_factors(saved: dict, r_old: np.ndarray, r_new: np.ndarray) -> dict:
    h_old, h_new = r_old[2] - r_old[1], r_new[2] - r_new[1]
    out = dict(saved)
    index = 0
    while f"block_{index:02d}_kappa" in saved:
        q = saved[f"block_{index:02d}_factors"]
        n_old = len(r_old) - 2
        columns = []
        for column in q.T:
            parts = []
            for component in (column[:n_old], column[n_old:]):
                values = np.concatenate([[0.0], component / np.sqrt(h_old), [0.0]])
                parts.append(CubicSpline(r_old, values)(r_new[1:-1]) * np.sqrt(h_new))
            columns.append(np.concatenate(parts))
        x = np.stack(columns, axis=1)
        # Lowdin orthonormalization keeps each orbital as close as possible.
        w, v = np.linalg.eigh(x.T @ x)
        out[f"block_{index:02d}_factors"] = x @ (v @ np.diag(w ** -0.5) @ v.T)
        index += 1
    return out


def project_positive(backend, blocks, sweeps: int = 5):
    """Remove the Dirac-sea admixture created by interpolation: Q <- qr(Pi Q)
    with Pi rebuilt from the field of the projected state, until it is stable."""
    leakage = []
    for _ in range(sweeps):
        _, h, _, pi = S.diagnose(backend, blocks)
        factors = []
        out = 0.0
        for b in blocks:
            q = b["factors"].detach()
            out += float(torch.sum((q - pi[S.block_name(b)] @ q).square()))
            factors.append(S._retract(q, torch.zeros_like(q), pi[S.block_name(b)]))
        leakage.append(float(np.sqrt(out)))
        blocks = S.with_factors(blocks, factors)
    return blocks, leakage


def delta_norms(backend, blocks, h, h_grad):
    frob, elements, count, delta_max = 0.0, [], 0, 0.0
    for b in blocks:
        name = S.block_name(b)
        q = b["factors"].detach()
        f = b["occupations"]
        delta = h_grad[name] - h[name]
        dq = (delta @ q) * f[None, :]
        residual = dq - q @ (q.T @ dq)
        frob += float(torch.sum(residual.square()))
        count += q.shape[1]
        elements.append(residual.reshape(-1))
        delta_max = max(delta_max, float(delta.abs().max()))
    return {
        "delta_max_abs_mev": delta_max,
        "delta_residual_per_orbital_mev": float(np.sqrt(frob / count)),
        "delta_residual_element_rms_mev": float(torch.sqrt(torch.mean(torch.cat(elements).square()))),
    }


def splitting(backend, blocks, h):
    levels = {(l["species"], l["kappa"], l["principal"]): l["energy_mev"]
              for l in S.block_spectra(backend, blocks, h)}
    a, b = levels.get(("n", 1, 1)), levels.get(("n", -2, 1))
    return None if a is None or b is None else a - b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--spacings", type=float, nargs="+", default=[0.2, 0.1, 0.05])
    parser.add_argument("--relax-spacings", type=float, nargs="*", default=[0.2, 0.1, 0.05])
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_default_dtype(torch.float64)
    summary = json.loads((args.result_dir / "summary.json").read_text())
    nucleus = summary["nucleus"]
    case = NucleusCase(summary["functional"], nucleus["z"], nucleus["n"], nucleus["a"])
    saved = dict(np.load(args.result_dir / "density_matrix_factors.npz"))
    r_old = saved["r"]
    rows = []
    for spacing in args.spacings:
        backend = DensityMatrixRHFBackend(case, device=torch.device(args.device), mesh_spacing=spacing,
                                          box_radius=float(r_old[-1]))
        state = interpolate_factors(saved, r_old, backend.r)
        blocks, leakage = project_positive(backend, S.load_state(backend, factors=state))
        report, h, h_grad, _ = S.diagnose(backend, blocks)
        row = {"mesh_spacing_fm": spacing, "points": len(backend.r),
               "sea_leakage_per_sweep": leakage, "same_state": report.as_dict(),
               "same_state_delta": delta_norms(backend, blocks, h, h_grad),
               "same_state_n1p_splitting_mev": splitting(backend, blocks, h)}
        if spacing in args.relax_spacings:
            relaxed, history = S.relax(backend, blocks, iterations=args.iterations)
            report1, h1, h_grad1, _ = S.diagnose(backend, relaxed)
            row["relaxed"] = {**report1.as_dict(), "iterations": history[-1]["iteration"],
                              **delta_norms(backend, relaxed, h1, h_grad1),
                              "n1p_splitting_mev": splitting(backend, relaxed, h1)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "grid_study.json").write_text(json.dumps({"case": summary["functional"] + " " + str(nucleus),
                                                           "box_radius_fm": float(r_old[-1]), "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
