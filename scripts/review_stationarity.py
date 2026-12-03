#!/usr/bin/env python3
"""Final-state stationarity and direct orbital relaxation of a saved RHF result.

Reports d_Sigma (last windowed field change of the training history), the
field-assembly residual (I-P)hQ, the frozen-projector energy residual
(Pi-P)h_grad Q, the probe step of normalized length 1e-4 along the energy
descent direction, and a direct orbital relaxation from the same state with
the changes of E/A, radii and the occupied spectrum.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from dpl_rhf.analysis import stationarity as S
from dpl_rhf.backends.base import NucleusCase
from dpl_rhf.rhf.backend import DensityMatrixRHFBackend


def _last_sigma_change(result_dir: Path):
    path = result_dir / "history.csv"
    rows = list(csv.DictReader(path.open())) if path.exists() else []
    for row in reversed(rows):
        value = row.get("sigma_window_change_kev", "")
        if value not in ("", "nan"):
            return float(value), int(float(row["epoch"]))
    return None, None


def _core_levels(result_dir: Path):
    path = result_dir / "core" / "single_particle_levels.csv"
    if not path.exists():
        return {}
    return {(r["species"], int(r["kappa"]), int(r["principal"])): float(r["core_energy_mev"])
            for r in csv.DictReader(path.open())}


def _spectrum_errors(levels, core):
    pairs = [(l["energy_mev"], core[(l["species"], l["kappa"], l["principal"])])
             for l in levels if (l["species"], l["kappa"], l["principal"]) in core]
    diff = np.array([a - b for a, b in pairs])
    return float(np.mean(np.abs(diff))) if diff.size else None, len(pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_default_dtype(torch.float64)
    summary = json.loads((args.result_dir / "summary.json").read_text())
    nucleus = summary["nucleus"]
    cfg = summary.get("training_config", {})
    backend = DensityMatrixRHFBackend(
        NucleusCase(summary["functional"], nucleus["z"], nucleus["n"], nucleus["a"]),
        device=torch.device(args.device),
        mesh_spacing=cfg.get("mesh_spacing", 0.1), box_radius=cfg.get("box_radius", 20.0))
    blocks = S.load_state(backend, args.result_dir)
    a = nucleus["a"]
    start = time.perf_counter()

    report0, h0, h_grad0, pi0 = S.diagnose(backend, blocks)
    sigma_change, sigma_epoch = _last_sigma_change(args.result_dir)
    # Reviewer probe: one normalized step of 1e-4 with the projector frozen.
    probe = S.descent_step(backend, blocks, h_grad0, pi0, 1.0e-4)
    probe_gain_kev_per_a = 1000.0 * (report0.energy_total_mev - S._energy_only(backend, probe)) / a

    core = _core_levels(args.result_dir)
    levels0 = S.block_spectra(backend, blocks, h0)
    mae0, matched = _spectrum_errors(levels0, core)

    trajectory = []
    relaxed, history = S.relax(backend, blocks, iterations=args.iterations,
                               log=lambda row: trajectory.append(row) or print(json.dumps(
                                   {k: row[k] for k in ("iteration", "energy_per_a_mev", "energy_residual_rms_mev",
                                                        "field_residual_rms_mev", "alpha")}), flush=True))
    report1, h1, _, _ = S.diagnose(backend, relaxed)
    levels1 = S.block_spectra(backend, relaxed, h1)
    mae1, _ = _spectrum_errors(levels1, core)
    shifts = [l1["energy_mev"] - l0["energy_mev"] for l0, l1 in zip(levels0, levels1)]

    result = {
        "case": {"model": summary["functional"], **nucleus},
        "final_state": {
            "d_sigma_kev": sigma_change, "d_sigma_epoch": sigma_epoch,
            **report0.as_dict(),
            "probe_step_1e-4_energy_gain_kev_per_a": probe_gain_kev_per_a,
            "occupied_level_mae_vs_core_mev": mae0, "matched_levels": matched,
        },
        "relaxed_state": {**report1.as_dict(), "occupied_level_mae_vs_core_mev": mae1,
                          "iterations": history[-1]["iteration"]},
        "changes_by_relaxation": {
            "energy_per_a_kev": 1000.0 * (report1.energy_per_a_mev - report0.energy_per_a_mev),
            "charge_radius_fm": report1.charge_radius_fm - report0.charge_radius_fm,
            "matter_radius_fm": report1.matter_radius_fm - report0.matter_radius_fm,
            "occupied_level_shift_max_abs_mev": float(np.max(np.abs(shifts))),
            "occupied_level_shift_mean_abs_mev": float(np.mean(np.abs(shifts))),
        },
        "reference_energy_per_a_difference_kev": (
            None if not (args.result_dir / "core" / "detailed_comparison.json").exists() else
            1000.0 * json.loads((args.result_dir / "core" / "detailed_comparison.json").read_text())
            ["differences"]["energy_per_a_no_com_mev"]),
        "seconds": time.perf_counter() - start,
        "levels": [{**l0, "relaxed_energy_mev": l1["energy_mev"]} for l0, l1 in zip(levels0, levels1)],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "stationarity.json").write_text(json.dumps(result, indent=2))
    with (args.out / "relaxation_trajectory.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(trajectory[-1]))
        writer.writeheader()
        writer.writerows(trajectory)
    print(json.dumps({k: result[k] for k in ("final_state", "relaxed_state", "changes_by_relaxation",
                                             "reference_energy_per_a_difference_kev")}, indent=2))


if __name__ == "__main__":
    main()
