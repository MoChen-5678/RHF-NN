"""Compare restored-factor O16 runs with the archived v4 density-matrix trial.

Reads saved CSV/JSON only; supports partially downloaded/running experiments.
No model evaluation, checkpoint loading, training, or Fortran invocation occurs.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import statistics

PROJECT = Path(__file__).resolve().parents[1]
MODELS = ("PKA1", "PKO2")
LABELS = {"original_precision": "Restored factor network", "v4_baseline": "v4 density-matrix network"}
NOTES = [
    "All energies exclude center-of-mass corrections. Restored-network epoch 0 is the initial evaluated state; later epochs count updates. Fortran SCF iterations have their own CSV and axis.",
    "The restored factor network and v4 density-matrix network use different representations and optimization methods; curves do not isolate a single optimization change.",
    "Cumulative compute seconds sum explicitly recorded state/step durations. For the restored network, epoch 0 records its initial forward; later durations cover the previous update plus current evaluation, excluding checkpoint I/O. Missing durations remain missing; wall-clock deltas are never substituted.",
    "v4 step seconds include its update and independent diagnostics, excluding initialization, checkpoint writing, export, startup, and pause/restart gaps.",
    "Restored-network elapsed_seconds is cumulative active training wall time including initialization and checkpoints, excluding downtime; it is distinct from summed compute time. Initialization/recompute per session, export, wrapper total, training-process time, and Fortran phase time are reported separately.",
    "Prior Fortran reference wall time is distinct from this run's recorded core_solve_seconds. Actual Fortran iteration curves use core_history.csv elapsed_seconds (including Core initialization); wrapper Fortran phase may also include comparison/export work.",
    "Sigma window change is an iteration-stability criterion, not the field error against Fortran. The threshold line uses the final run's reported criterion (or the explicitly requested fallback for partial results); it does not certify a ground state or mesh accuracy. Earlier history values are preserved if a run changes threshold.",
    "The old v4 run did not record Sigma window changes. No baseline Sigma curve is reconstructed or invented.",
    "Summary exported energy and the last history energy are separate columns; absent final summaries are labeled partial, never converged.",
]


def number(value):
    if value is None or value == "":
        return None
    try:
        answer = float(value)
    except (TypeError, ValueError):
        return None
    return answer if math.isfinite(answer) else None


def first_number(mapping, *keys):
    return next((value for key in keys if (value := number(mapping.get(key))) is not None), None)


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def read_history(path):
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return [row for row in csv.DictReader(handle) if number(row.get("epoch")) is not None]


def validate_case(summary, model, path):
    case = summary.get("nucleus", summary.get("case", {}))
    functional = summary.get("functional", case.get("model"))
    if functional is not None and functional != model:
        raise ValueError(f"{path}: expected {model}, got {functional}")
    if any(case.get(key, 8) != 8 for key in ("z", "n")):
        raise ValueError(f"{path}: expected O16, Z=N=8")


def load_run(directory, model, version, reference_energy):
    summary = read_json(directory / "summary.json")
    validate_case(summary, model, directory)
    history = read_history(directory / "history.csv")
    convergence = summary.get("convergence", {})
    timing = dict(summary.get("timing", {}))
    timing.update(read_json(directory / "timing.json"))
    timing.update(read_json(directory / "wrapper_timing.json"))
    cumulative = 0.0
    complete_durations = True
    rows = []
    seen = set()
    for raw in history:
        epoch = int(float(raw["epoch"]))
        if epoch in seen:
            raise ValueError(f"{directory}: duplicate epoch {epoch}; cannot sum time reliably")
        seen.add(epoch)
        duration = first_number(raw, "step_compute_seconds", "compute_seconds", "seconds", "step_seconds")
        if duration is not None and duration < 0:
            raise ValueError(f"{directory}: negative step duration at epoch {epoch}")
        complete_durations = complete_durations and duration is not None
        if complete_durations:
            cumulative += duration
        energy = first_number(raw, "energy_per_a_no_com_mev")
        sigma = first_number(raw, "sigma_change_kev", "sigma_window_change_kev", "max_sigma_change_kev")
        row = dict(model=model, version=version, source=str(directory), epoch=epoch,
                   normalized_energy_per_a_mev=energy,
                   normalized_fortran_gap_kev_per_a=1000*(energy-reference_energy)
                   if energy is not None and reference_energy is not None else None,
                   normalized_step_compute_seconds=duration,
                   normalized_cumulative_compute_seconds=cumulative if complete_durations else None,
                   normalized_active_training_wall_seconds=first_number(raw, "elapsed_seconds", "training_elapsed_seconds"),
                   normalized_sigma_window_change_kev=sigma)
        # Preserve every recorded field, including future diagnostics and per-channel Sigma values.
        row.update({"raw_"+key: value for key, value in raw.items() if key is not None})
        rows.append(row)
    last = rows[-1] if rows else {}
    exported_energy = first_number(summary, "energy_per_a_no_com_mev")
    energy = exported_energy if exported_energy is not None else last.get("normalized_energy_per_a_mev")
    diagnostics = summary.get("diagnostics", {})
    core = read_json(directory / "core" / "detailed_comparison.json")
    status = summary.get("termination_status", convergence.get("stop_reason", convergence.get("status")))
    if not status:
        status = "final_summary_no_status" if summary else ("partial_history" if rows else "pending_or_missing")
    converged = convergence.get("converged", summary.get("convergence_verified")) if summary else None
    durations = [row["normalized_step_compute_seconds"] for row in rows]
    result = dict(model=model, version=version, source=str(directory),
                  status=status, converged=converged, states_recorded=len(rows),
                  epochs_completed=last.get("epoch"),
                  exported_epoch=summary.get("exported_epoch", summary.get("best_epoch")),
                  exported_state=summary.get("exported_state"),
                  last_epoch=last.get("epoch"), exported_energy_per_a_mev=exported_energy,
                  last_history_energy_per_a_mev=last.get("normalized_energy_per_a_mev"),
                  energy_per_a_mev=energy, fortran_energy_per_a_mev=reference_energy,
                  fortran_gap_kev_per_a=1000*(energy-reference_energy)
                  if energy is not None and reference_energy is not None else None,
                  sigma_window_change_kev=last.get("normalized_sigma_window_change_kev"),
                  sigma_threshold_kev=first_number(convergence, "sigma_tolerance_kev", "sigma_threshold_kev", "threshold_kev"),
                  sigma_window_epochs=first_number(convergence, "window_epochs"),
                  sigma_consecutive_epochs_required=first_number(convergence, "consecutive_epochs_required"),
                  cumulative_recorded_compute_seconds=last.get("normalized_cumulative_compute_seconds"),
                  median_recorded_step_seconds=statistics.median(durations)
                  if durations and all(value is not None for value in durations) else None,
                  active_training_wall_seconds=first_number(timing, "training_wall_seconds")
                  if first_number(timing, "training_wall_seconds") is not None
                  else last.get("normalized_active_training_wall_seconds"),
                  initialization_seconds_this_session=first_number(timing, "initialization_seconds_this_session", "initialization_seconds", "init_seconds"),
                  resume_recompute_seconds_this_session=first_number(timing, "resume_recompute_seconds_this_session"),
                  export_seconds=first_number(timing, "export_seconds", "final_export_seconds"),
                  wrapper_total_seconds=first_number(timing, "wrapper_total_seconds"),
                  training_process_seconds=first_number(timing, "training_process_seconds"),
                  fortran_phase_seconds=first_number(timing, "fortran_phase_seconds"),
                  fortran_reference_wall_seconds=None,
                  current_core_solve_seconds=first_number(core, "core_solve_seconds"),
                  current_core_initialization_seconds=first_number(core, "core_initialization_seconds"),
                  rms_matter_fm=first_number(diagnostics, "rms_matter_no_com"),
                  full_residual_mev=first_number(diagnostics, "full_commutator_rms_mev"),
                  core_comparison_energy_gap_kev_per_a=None)
    core_gap = first_number(core.get("differences", {}), "energy_per_a_no_com_mev")
    if core_gap is not None:
        result["core_comparison_energy_gap_kev_per_a"] = 1000*core_gap
    return result, rows, {"summary": summary, "timing": timing, "core_comparison": core}


def load_core_history(directory, model):
    path = directory/"core"/"core_history.csv"
    if not path.exists():
        return []
    rows = []
    with path.open(newline="") as handle:
        for raw in csv.DictReader(handle):
            iteration = number(raw.get("iteration"))
            if iteration is None:
                continue
            row = dict(model=model, source=str(path), scf_iteration=int(iteration),
                       energy_per_a_no_com_mev=number(raw.get("energy_per_a_no_com_mev")),
                       elapsed_seconds_including_core_initialization=number(raw.get("elapsed_seconds")),
                       iteration_seconds=number(raw.get("iteration_seconds")),
                       initialization_seconds=number(raw.get("initialization_seconds")),
                       residual=number(raw.get("residual")))
            row.update({"raw_"+key: value for key, value in raw.items() if key is not None})
            rows.append(row)
    return rows


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def make_plots(rows, summaries, core_rows, out, sigma_threshold_kev):
    os.environ.setdefault("MPLCONFIGDIR", str(out / ".matplotlib-cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    final_summaries = all(s["exported_energy_per_a_mev"] is not None for s in summaries)
    training_title = ("Different network representations; final training summaries available"
                      if final_summaries else
                      "Different network representations; saved measurements, including partial runs")

    specs = (
        ("energy_epoch", "epoch", "normalized_energy_per_a_mev", "Epoch", "E/A, no CoM (MeV)"),
        ("energy_compute_time", "normalized_cumulative_compute_seconds", "normalized_energy_per_a_mev", "Cumulative recorded compute time (s)", "E/A, no CoM (MeV)"),
        ("sigma_compute_time", "normalized_cumulative_compute_seconds", "normalized_sigma_window_change_kev", "Cumulative recorded compute time (s)", "Sigma window change (keV)"),
        ("step_time", "epoch", "normalized_step_compute_seconds", "Epoch", "Recorded step compute time (s)"),
    )
    for filename, xkey, ykey, xlabel, ylabel in specs:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        for axis, model in zip(axes, MODELS):
            plotted = False
            for version, color in (("original_precision", "tab:blue"), ("v4_baseline", "tab:orange")):
                points = [(row[xkey], row[ykey]) for row in rows
                          if row["model"] == model and row["version"] == version
                          and row.get(xkey) is not None and row.get(ykey) is not None]
                if points:
                    axis.plot(*zip(*points), color=color, label=LABELS[version])
                    plotted = True
            if filename.startswith("energy"):
                reference = next(s["fortran_energy_per_a_mev"] for s in summaries if s["model"] == model)
                if reference is not None:
                    axis.axhline(reference, color="black", ls=":", label="Fortran reference")
            if filename == "sigma_compute_time":
                threshold = next((s["sigma_threshold_kev"] for s in summaries
                                  if s["model"] == model and s["version"] == "original_precision"
                                  and s["sigma_threshold_kev"] is not None), sigma_threshold_kev)
                axis.axhline(threshold, color="black", ls=":", label=f"{threshold:g} keV current threshold")
                values = [r[ykey] for r in rows if r["model"] == model and r.get(ykey) is not None]
                if values and min(values) > 0:
                    axis.set_yscale("log")
                    axis.set_ylim(bottom=.8*min(threshold, min(values)))
                else:
                    axis.set_yscale("symlog", linthresh=.01)
                    axis.set_ylim(bottom=0)
                axis.text(.02, .02, "v4: Sigma change not recorded", transform=axis.transAxes, fontsize=8)
            if not plotted:
                axis.text(.5, .5, "No recorded points yet", ha="center", transform=axis.transAxes)
            axis.set(title=model+" O16", xlabel=xlabel, ylabel=ylabel)
            axis.grid(alpha=.25)
            if axis.get_legend_handles_labels()[0]:
                axis.legend(fontsize=8)
        fig.suptitle(training_title)
        fig.tight_layout()
        fig.savefig(out/(filename+".png"), dpi=180)
        fig.savefig(out/(filename+".pdf"))
        plt.close(fig)

    for filename, xkey, xlabel in (
        ("fortran_energy_time", "elapsed_seconds_including_core_initialization", "Fortran elapsed time incl. initialization (s)"),
        ("fortran_energy_iterations", "scf_iteration", "Fortran SCF iteration"),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        for axis, model in zip(axes, MODELS):
            points = [(row[xkey], row["energy_per_a_no_com_mev"]) for row in core_rows
                      if row["model"] == model and row.get(xkey) is not None
                      and row["energy_per_a_no_com_mev"] is not None]
            if points:
                axis.plot(*zip(*points), color="black", label="This run: Fortran SCF")
                axis.legend(fontsize=8)
            else:
                axis.text(.5, .5, "Fortran iteration history not available yet", ha="center", transform=axis.transAxes)
            axis.set(title=model+" O16", xlabel=xlabel, ylabel="E/A, no CoM (MeV)")
            axis.grid(alpha=.25)
        fig.tight_layout()
        fig.savefig(out/(filename+".png"), dpi=180)
        fig.savefig(out/(filename+".pdf"))
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for axis, model in zip(axes, MODELS):
        points = [(r["normalized_active_training_wall_seconds"], r["normalized_energy_per_a_mev"])
                  for r in rows if r["model"] == model and r["version"] == "original_precision"
                  and r.get("normalized_active_training_wall_seconds") is not None
                  and r.get("normalized_energy_per_a_mev") is not None]
        if points:
            axis.plot(*zip(*points), label="Restored network: active training wall", color="tab:blue")
        points = [(r["elapsed_seconds_including_core_initialization"], r["energy_per_a_no_com_mev"])
                  for r in core_rows if r["model"] == model
                  and r.get("elapsed_seconds_including_core_initialization") is not None
                  and r.get("energy_per_a_no_com_mev") is not None]
        if points:
            axis.plot(*zip(*points), label="Fortran: solve wall incl. initialization", color="black")
        axis.set(title=model+" O16", xlabel="Recorded elapsed wall time (s)", ylabel="E/A, no CoM (MeV)")
        axis.text(.02, .02, "v4: end-to-end elapsed time not recorded", transform=axis.transAxes, fontsize=8)
        axis.grid(alpha=.25)
        if axis.get_legend_handles_labels()[0]:
            axis.legend(fontsize=8)
        else:
            axis.text(.5, .5, "No recorded elapsed-time series yet", ha="center", transform=axis.transAxes)
    fig.suptitle("Initialization included; final export excluded; see timing columns for exact scopes")
    fig.tight_layout()
    fig.savefig(out/"energy_elapsed_time.png", dpi=180)
    fig.savefig(out/"energy_elapsed_time.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=PROJECT/"outputs/original_precision_O16_20261108")
    parser.add_argument("--baseline-root", type=Path, default=PROJECT/"outputs/hard_v4_remote_O16_20261108")
    parser.add_argument("--reference-root", type=Path, default=PROJECT/"outputs/operator_fortran_reference_20261108/references")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--sigma-threshold-kev", type=float, default=1.,
                        help="plot threshold for partial runs without a final summary; recorded final threshold takes precedence")
    args = parser.parse_args()
    if not math.isfinite(args.sigma_threshold_kev) or args.sigma_threshold_kev <= 0:
        parser.error("--sigma-threshold-kev must be positive and finite")
    out = args.out or args.run_root/"comparison"
    out.mkdir(parents=True, exist_ok=True)
    summaries, rows, details, core_rows = [], [], {}, []
    for model in MODELS:
        reference = read_json(args.reference_root/model/"O16"/"summary.json")
        ref_energy = first_number(reference.get("observables", {}), "e_per_A_no_com")
        for version, directory in (("original_precision", args.run_root/(model+"_O16")),
                                   ("v4_baseline", args.baseline_root/(model+"_O16_h01"))):
            summary, history, metadata = load_run(directory, model, version, ref_energy)
            summary["fortran_reference_wall_seconds"] = first_number(reference, "wall_seconds")
            summaries.append(summary)
            rows.extend(history)
            details[model+"_"+version] = metadata
        core_rows.extend(load_core_history(args.run_root/(model+"_O16"), model))
    write_csv(out/"summary.csv", summaries)
    write_csv(out/"history.csv", rows)
    write_csv(out/"fortran_history.csv", core_rows)
    (out/"comparison.json").write_text(json.dumps({"notes": NOTES,
        "partial_run_plot_sigma_threshold_kev": args.sigma_threshold_kev,
        "rows": summaries, "details": details}, indent=2, allow_nan=False)+"\n")
    if not args.no_plot:
        make_plots(rows, summaries, core_rows, out, args.sigma_threshold_kev)
    print(out)


if __name__ == "__main__":
    main()
