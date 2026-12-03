"""Plot one restored RHF run and its independently timed Core reference.

Usage: python scripts/plot_rhf_precision_run.py --run-dir outputs/PKA1/O16
Missing reference data remain missing; no iteration-to-time interpolation is used.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def read_csv(path):
    if not path.is_file():
        return []
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def number(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def first_number(*values):
    return next((n for value in values if (n := number(value)) is not None), None)


def points(rows, xkey, ykey, *, positive_y=False):
    pairs = [(number(row.get(xkey)), number(row.get(ykey))) for row in rows]
    return [(x, y) for x, y in pairs if x is not None and y is not None
            and (not positive_y or y > 0)]


def plot_points(axis, rows, xkey, ykey, label, **kwargs):
    values = points(rows, xkey, ykey)
    if values:
        axis.plot(*zip(*values), label=label, **kwargs)
    return len(values)


def build_report(run, summary, history, comparison, core_history, external_timing):
    last = history[-1] if history else {}
    conv = summary.get("convergence") or {}
    timing = summary.get("timing") or {}
    core = comparison.get("core") or {}
    case = summary.get("nucleus") or comparison.get("case") or {}
    nn_e = first_number(summary.get("energy_per_a_no_com_mev"), last.get("energy_per_a_no_com_mev"))
    nn_total = first_number(summary.get("energy_total_no_com_mev"), last.get("energy_total_no_com_mev"))
    core_e = first_number(core.get("e_per_A_no_com"),
                          (core_history[-1] if core_history else {}).get("energy_per_a_no_com_mev"))
    core_total = first_number(core.get("e_total_no_com"),
                              (core_history[-1] if core_history else {}).get("energy_total_no_com_mev"))
    a = number(case.get("a"))
    delta_e = 1000 * (nn_e - core_e) if nn_e is not None and core_e is not None else None
    delta_total = 1000 * (nn_total - core_total) if nn_total is not None and core_total is not None else None
    if delta_total is None and delta_e is not None and a is not None:
        delta_total = a * delta_e
    state_seconds = [number(row.get("seconds")) for row in history]
    recorded = sum(state_seconds) if state_seconds and all(x is not None for x in state_seconds) else None
    core_seconds = first_number(comparison.get("core_solve_seconds"),
                                (core_history[-1] if core_history else {}).get("elapsed_seconds"))
    diag = summary.get("diagnostics") or {}
    core_converged = comparison.get("core_converged")
    report = {
        "run_dir": str(run.resolve()),
        "model": summary.get("functional") or comparison.get("case", {}).get("model"),
        "nucleus": {key: case.get(key) for key in ("z", "n", "a")},
        "solver": summary.get("solver"),
        "status": summary.get("termination_status", "history_only_no_final_summary"),
        "summary_present": bool(summary),
        "epoch": first_number(summary.get("exported_epoch"), last.get("epoch")),
        "sigma_converged": conv.get("converged"),
        "sigma_threshold_kev": number(conv.get("threshold_kev")),
        "sigma_window_change_kev": first_number(conv.get("final_change_kev"), last.get("sigma_window_change_kev")),
        "sigma_window_epochs": conv.get("window_epochs"),
        "sigma_consecutive_epochs_required": conv.get("consecutive_epochs_required"),
        "sigma_consecutive_epochs": conv.get("consecutive_epochs"),
        "energy_per_a_no_com_mev": nn_e,
        "energy_total_no_com_mev": nn_total,
        "fortran_energy_per_a_no_com_mev": core_e,
        "fortran_energy_total_no_com_mev": core_total,
        "nn_minus_fortran_kev_per_a": delta_e,
        "nn_minus_fortran_kev_total": delta_total,
        "fortran_converged": core_converged,
        "fortran_reference_status": ("missing" if core_e is None else
                                      "converged" if core_converged is True else
                                      "not_converged" if core_converged is False else "convergence_not_recorded"),
        "stationarity_rms_mev": first_number(last.get("stationarity_rms_mev"), diag.get("projected_stationarity_rms_mev")),
        "stationary_solution_verified": summary.get("stationary_solution_verified"),
        "training_wall_seconds": number(timing.get("training_wall_seconds")),
        "recorded_state_seconds": first_number(timing.get("recorded_state_seconds"), recorded),
        "last_history_elapsed_seconds": number(last.get("elapsed_seconds")),
        "initialization_seconds_this_session": number(timing.get("initialization_seconds_this_session")),
        "export_seconds": number(timing.get("export_seconds")),
        "fortran_solve_seconds": core_seconds,
        "fortran_initialization_seconds": number(comparison.get("core_initialization_seconds")),
        "training_wall_scope": timing.get("wall_scope"),
        "recorded_state_scope": timing.get("state_seconds_scope"),
        "external_process_timing": external_timing or None,
        "notes": ["Sigma convergence is windowed local-field stability, not a Fortran error threshold or stationarity certificate.",
                  "NN elapsed time and independent Core elapsed time use their recorded values; absent times are not reconstructed.",
                  "Energy differences are signed NN minus Fortran, without center-of-mass correction."],
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir
    if not run.is_dir():
        parser.error("--run-dir must be an existing run directory")
    summary = read_json(run / "summary.json")
    history = read_csv(run / "history.csv")
    if not summary and not history:
        parser.error("run has neither summary.json nor history.csv")
    comparison = read_json(run / "core" / "detailed_comparison.json")
    core_history = read_csv(run / "core" / "core_history.csv")
    external_timing = read_json(run / "timing.json")
    report = build_report(run, summary, history, comparison, core_history, external_timing)
    (run / "precision_comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/rhf-precision-matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    energy_axis, time_axis, sigma_axis, step_axis = axes.flat
    plot_points(energy_axis, history, "epoch", "energy_per_a_no_com_mev", "NN")
    if report["fortran_energy_per_a_no_com_mev"] is not None:
        energy_axis.axhline(report["fortran_energy_per_a_no_com_mev"], ls="--", color="black", label="Fortran final")
    energy_axis.set(xlabel="NN epoch", ylabel="E/A without CoM (MeV)", title="Energy by epoch")
    plot_points(time_axis, history, "elapsed_seconds", "energy_per_a_no_com_mev", "NN elapsed")
    count = plot_points(time_axis, core_history, "elapsed_seconds", "energy_per_a_no_com_mev", "Fortran elapsed", marker=".", ms=3)
    if not count and report["fortran_solve_seconds"] is not None and report["fortran_energy_per_a_no_com_mev"] is not None:
        time_axis.scatter([report["fortran_solve_seconds"]], [report["fortran_energy_per_a_no_com_mev"]], label="Fortran final (measured time)", color="black")
    if report["fortran_solve_seconds"] is None:
        time_axis.text(.02, .03, "Fortran timing unavailable", transform=time_axis.transAxes, fontsize=9)
    time_axis.set(xlabel="Recorded elapsed time (s)", ylabel="E/A without CoM (MeV)", title="Energy by actual elapsed time")
    sigma = points(history, "epoch", "sigma_window_change_kev", positive_y=True)
    if sigma:
        sigma_axis.plot(*zip(*sigma), label="Sigma +/- window change")
    else:
        sigma_axis.text(.03, .08, "No positive window changes recorded yet", transform=sigma_axis.transAxes, fontsize=9)
    zero_sigma = [x for x, y in points(history, "epoch", "sigma_window_change_kev") if y == 0]
    if zero_sigma:
        sigma_axis.text(.03, .02, f"{len(zero_sigma)} exact zeros omitted on log scale", transform=sigma_axis.transAxes, fontsize=8)
    threshold = report["sigma_threshold_kev"]
    if threshold is None:
        threshold = 10.0
        threshold_label = "default 10 keV (run threshold unrecorded)"
    else:
        threshold_label = f"configured {threshold:g} keV"
    sigma_axis.axhline(threshold, color="black", ls="--", label=threshold_label)
    sigma_axis.set(yscale="log", xlabel="NN epoch", ylabel="Maximum window change (keV)", title="Local-field stability")
    plot_points(step_axis, history, "epoch", "seconds", "Recorded state seconds")
    step_axis.set(xlabel="NN epoch", ylabel="Seconds", title="Per-state compute time (epoch 0 is initialization forward)")
    for ax in axes.flat:
        ax.grid(alpha=.2)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
    case = report["nucleus"]
    fig.suptitle(f"{report['model'] or run.name} Z={case['z']} N={case['n']} A={case['a']} | {report['status']} | Sigma converged: {report['sigma_converged']}")
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(run / ("training_comparison." + suffix), dpi=180)
    plt.close(fig)
    print(json.dumps({"run_dir": str(run), "status": report["status"],
                      "sigma_converged": report["sigma_converged"],
                      "fortran_reference_status": report["fortran_reference_status"]}))


if __name__ == "__main__":
    main()
