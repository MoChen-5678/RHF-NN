from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import torch

from dpl_rhf.backends.base import NucleusCase
from dpl_rhf.rhf.backend import DensityMatrixRHFBackend
from dpl_rhf.rhf.trainer import RHFTrainingConfig, build_network, save_result
from dpl_rhf.training.field_convergence import SigmaConvergenceTracker


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved RHF state without optimizer updates")
    parser.add_argument("checkpoint")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--out", default="outputs/rhf/evaluation")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--stopped-by-user", action="store_true")
    args = parser.parse_args()
    if args.torch_threads < 1:
        parser.error("--torch-threads must be positive")
    torch.set_num_threads(args.torch_threads)
    torch.set_num_interop_threads(1)
    start = time.perf_counter()
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else
        "cpu" if args.device == "auto" else args.device
    )
    payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
    case = NucleusCase(**payload["case"])
    config = RHFTrainingConfig(**payload["config"])
    backend = DensityMatrixRHFBackend(case, device=device, mesh_spacing=config.mesh_spacing,
                                      box_radius=config.box_radius)
    network = build_network(backend, config)
    incompatible = network.load_state_dict(payload["model_state"], strict=False)
    missing = [
        key for key in incompatible.missing_keys
        if not key.endswith(".tail_energies_mev")
    ]
    if missing or incompatible.unexpected_keys:
        raise RuntimeError(
            f"incompatible checkpoint: missing={missing}, "
            f"unexpected={incompatible.unexpected_keys}"
        )
    projectors = payload.get("positive_projectors")
    if config.no_sea_projection and projectors is None:
        raise ValueError("checkpoint is missing the positive projectors needed to reproduce its state")
    network.set_positive_projectors(projectors)
    network.eval()
    result = backend.evaluate(network(), create_graph=False)
    history = payload.get("history", [])
    if history and not math.isclose(result.energy_total_no_com,
            float(history[-1]["energy_total_no_com_mev"]), rel_tol=0., abs_tol=1.e-6):
        raise ValueError("re-evaluated energy differs from the saved checkpoint state")
    convergence = payload.get("convergence")
    if payload.get("sigma_tracker"):
        tracker = SigmaConvergenceTracker.from_state_dict(payload["sigma_tracker"])
        convergence = dict(criterion="maximum local Sigma +/- change over n,p and interior nodes",
            scope="iteration_stability_not_reference_error_or_stationarity",
            threshold_kev=tracker.threshold_kev, window_epochs=tracker.window,
            consecutive_epochs_required=tracker.patience, converged=tracker.converged,
            consecutive_epochs=tracker.streak,
            final_change_kev=history[-1].get("sigma_window_change_kev") if history else None,
            epochs_completed=int(history[-1]["epoch"]) if history else payload.get("epoch"),
            criterion_change=payload.get("criterion_change"))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    timing = dict(training_wall_seconds=payload.get("training_wall_seconds"),
                  checkpoint_evaluation_seconds=time.perf_counter()-start,
                  evaluation_optimizer_steps=0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_result(out, backend, network, result, config, history, convergence, timing)
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["termination_status"] = "stopped_by_user" if args.stopped_by_user else "evaluation_only"
    summary["evaluation"] = dict(checkpoint=str(Path(args.checkpoint).resolve()),
        optimizer_steps=0, positive_projectors_restored=projectors is not None,
        energy_matches_saved_history=bool(history))
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"E/A(no CoM)={result.energy_per_a_no_com:.8f} MeV")


if __name__ == "__main__":
    main()
