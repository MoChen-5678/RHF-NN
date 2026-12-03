"""CSV and plots for downloaded v4 O16 feasibility/energy trials; no model execution.

python scripts/compare_o16_v4.py --v4-root outputs/downloaded_v4
Reads initialization.json, history.csv, summary.json and failure.json only.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

from compare_o16_versions import PROJECT, read_json, read_history, number, reference_row, training_row


STEPS = (10, 25, 50, 100)


def sum_recorded(history, key):
    if not history:
        return 0.0
    values = [number(row.get(key)) for row in history]
    return sum(values) if all(value is not None for value in values) else None


def pick_run(root, explicit, model):
    if explicit is not None:
        return explicit
    if root is None or not root.exists():
        return None
    candidates = set()
    for filename in ("summary.json", "initialization.json", "failure.json", "history.csv"):
        for path in root.rglob(filename):
            if model in path.parent.name and "O16" in path.parent.name:
                candidates.add(path.parent)
    if len(candidates) > 1:
        raise ValueError(f"Multiple {model} runs; choose --v4-{model.lower()}: {sorted(candidates)}")
    return next(iter(candidates), None)


def empty(model, version, stage, source):
    return dict(model=model, version=version, stage=stage, epoch=None, status="pending_or_missing",
                energy_per_a_mev=None, fortran_energy_per_a_mev=None,
                delta_fortran_kev_per_a=None, feasible_initial_energy_per_a_mev=None,
                decrease_from_feasible_initial_kev_per_a=None, reference_gap_reduction_fraction=None,
                rms_matter_fm=None, full_residual_mev=None, constraint_inf=None,
                current_sea_weight=None, n_number_error=None, z_number_error=None,
                max_idempotency_error=None, normal_iterations_this_step=None,
                cg_iterations_this_step=None, normal_iterations_cumulative=None,
                cg_iterations_cumulative=None, initialization_normal_iterations=None,
                initialization_cg_iterations=None, recorded_epoch_seconds_cumulative=None,
                energy_evaluations_total=None, constraint_evaluations_total=None,
                domain_evaluations_total=None, residual_normalization=None,
                discretization=None, source=str(source) if source else None)


def metrics(row, values):
    mapping = {"energy_per_a_mev": "energy_per_a_no_com_mev", "rms_matter_fm": "rms_matter_no_com",
               "full_residual_mev": "full_commutator_rms_mev", "constraint_inf": "max_constraint_inf",
               "n_number_error": "n_number_error", "z_number_error": "z_number_error",
               "max_idempotency_error": "max_idempotency_error"}
    for output, source in mapping.items():
        row[output] = number(values.get(source))
    row["current_sea_weight"] = number(values.get("current_sea_weight", values.get("dirac_sea_weight")))


def v4_rows(model, directory):
    summary = (read_json(directory/"summary.json") or {}) if directory else {}
    failure = (read_json(directory/"failure.json") or {}) if directory else {}
    initialization = ((read_json(directory/"initialization.json") or {}) if directory else {})
    initialization = initialization or summary.get("initialization", {}) or failure.get("initialization", {})
    history = read_history(directory) if directory else []
    if summary and summary.get("solver") != "rhf-density-operator-v4":
        raise ValueError(f"{directory}: not a v4 summary")
    case = summary.get("nucleus", failure.get("case", {}))
    if case and (case.get("model") != model or case.get("z") != 8 or case.get("n") != 8):
        raise ValueError(f"{directory}: expected {model} O16")
    by_epoch = {int(float(row["epoch"])): row for row in history if row.get("epoch")}
    init_normal = number(initialization.get("normal_iterations"))
    init_cg = number(initialization.get("cg_iterations"))
    baseline = number(initialization.get("feasible_energy_per_a_mev"))
    stages = [("seed_before_feasibility", None), ("feasible_initial", 0)]
    stages += [(f"epoch_{epoch}", epoch) for epoch in STEPS]
    if by_epoch and max(by_epoch) not in STEPS:
        stages.append(("latest_recorded", max(by_epoch)))
    rows = []
    for stage, epoch in stages:
        row = empty(model, "v4", stage, directory)
        row.update(epoch=epoch, feasible_initial_energy_per_a_mev=baseline,
                   initialization_normal_iterations=init_normal, initialization_cg_iterations=init_cg,
                   residual_normalization="g-weighted full commutator RMS",
                   discretization=summary.get("training_config", failure.get("config", {})).get("discretization"))
        if stage == "seed_before_feasibility":
            row["energy_per_a_mev"] = number(initialization.get("seed_energy_per_a_mev"))
            if row["energy_per_a_mev"] is not None:
                row["status"] = "seed_energy_before_constraint_restoration"
            # No claim that post-restoration Cinf describes the raw seed.
        elif stage == "feasible_initial":
            row.update(energy_per_a_mev=baseline,
                       constraint_inf=number(initialization.get("independent_constraint_inf", initialization.get("constraint_inf"))),
                       normal_iterations_cumulative=init_normal, cg_iterations_cumulative=init_cg)
            if baseline is not None:
                row["status"] = "feasible_initial"
            elif failure:
                row["status"] = "failed_"+str(failure.get("stage", "initialization"))
        elif epoch in by_epoch:
            values = by_epoch[epoch]
            metrics(row, values)
            row["status"] = values.get("step_status", "recorded")
            row["normal_iterations_this_step"] = number(values.get("normal_iterations"))
            row["cg_iterations_this_step"] = number(values.get("cg_iterations"))
            prefix = [entry for step, entry in by_epoch.items() if step <= epoch]
            complete_prefix = set(step for step in by_epoch if step <= epoch) == set(range(1, epoch+1))
            normal = sum_recorded(prefix, "normal_iterations") if complete_prefix else None
            cg = sum_recorded(prefix, "cg_iterations") if complete_prefix else None
            row["normal_iterations_cumulative"] = init_normal+normal if init_normal is not None and normal is not None else None
            row["cg_iterations_cumulative"] = init_cg+cg if init_cg is not None and cg is not None else None
            row["recorded_epoch_seconds_cumulative"] = sum_recorded(prefix, "seconds") if complete_prefix else None
            if number(values.get("uniform_variational_quadrature")) == 1:
                row["discretization"] = "uniform_variational"
        if by_epoch and epoch == max(by_epoch) and summary:
            row["status"] = summary.get("termination_status", row["status"])
            counts = summary.get("solver_counts", {})
            for key in ("energy_evaluations", "constraint_evaluations", "domain_evaluations"):
                row[key+"_total"] = number(counts.get(key))
        rows.append(row)
    return rows, history, initialization


def old_rows(model, v1_root, v3_root, reference_root):
    reference = reference_row(model, reference_root/model/"O16")
    output = []
    for version, directory in (("Fortran", reference_root/model/"O16"),
                               ("v1", v1_root/model), ("v3", v3_root/f"{model}_O16_h01")):
        row = empty(model, version, "reference" if version == "Fortran" else "last_available", directory)
        if version == "Fortran":
            source = reference
            row.update(energy_per_a_mev=source["energy_per_a_mev"], rms_matter_fm=source["rms_matter_fm"],
                       status=source["termination_status"], discretization="Core reference")
        else:
            source, history = training_row(model, version, directory)
            if source["energy_per_a_mev"] is not None:
                for key in ("energy_per_a_mev", "rms_matter_fm", "current_sea_weight", "n_number_error", "z_number_error", "max_idempotency_error", "discretization"):
                    row[key] = source[key]
                row.update(full_residual_mev=source["full_residual_mev"], epoch=source["epochs_completed"], status=source["termination_status"])
            elif history:
                metrics(row, history[-1])
                row.update(epoch=int(float(history[-1]["epoch"])), status="history_only_no_final_export",
                           discretization="uniform_variational" if number(history[-1].get("uniform_variational_quadrature")) == 1 else None)
            row["recorded_epoch_seconds_cumulative"] = sum_recorded(history, "seconds") if history else None
            row["residual_normalization"] = "unweighted blocks (v1)" if version == "v1" else "g-weighted full commutator RMS"
        output.append(row)
    return output, reference["energy_per_a_mev"]


def add_comparisons(row, reference):
    energy, baseline = row["energy_per_a_mev"], row["feasible_initial_energy_per_a_mev"]
    row["fortran_energy_per_a_mev"] = reference
    if energy is not None and reference is not None:
        row["delta_fortran_kev_per_a"] = 1000*(energy-reference)
    if row["version"] == "v4" and row["stage"] != "seed_before_feasibility" and energy is not None and baseline is not None:
        row["decrease_from_feasible_initial_kev_per_a"] = 1000*(baseline-energy)
        if reference is not None and abs(baseline-reference) > 1e-12:
            row["reference_gap_reduction_fraction"] = 1-abs(energy-reference)/abs(baseline-reference)


def make_plot(rows, histories, initializations, out):
    os.environ.setdefault("MPLCONFIGDIR", str(out/".matplotlib-cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex="col")
    for column, model in enumerate(("PKA1", "PKO2")):
        selected = [row for row in rows if row["model"] == model]
        history, init = histories[model], initializations[model]
        for version, color, style in (("Fortran", "black", ":"), ("v1", "tab:gray", "--"), ("v3", "tab:orange", "-.")):
            item = next(row for row in selected if row["version"] == version)
            if item["energy_per_a_mev"] is not None:
                axes[0, column].axhline(item["energy_per_a_mev"], color=color, ls=style, alpha=.8, label=version+" reference/last")
        baseline = number(init.get("feasible_energy_per_a_mev"))
        seed = number(init.get("seed_energy_per_a_mev"))
        if seed is not None:
            axes[0, column].scatter([0], [seed], marker="x", color="red", label="seed before feasibility")
        if baseline is not None:
            axes[0, column].scatter([0], [baseline], marker="o", color="tab:blue", label="feasible initial")
        for axis, key, label in ((axes[0, column], "energy_per_a_no_com_mev", "v4 E/A"),
                                 (axes[1, column], "full_commutator_rms_mev", "v4 full R (g-weighted)"),
                                 (axes[2, column], "max_constraint_inf", "C infinity"),
                                 (axes[2, column], "current_sea_weight", "sea weight (squared leakage)")):
            points = [(number(entry.get("epoch")), number(
                entry.get(key, entry.get("dirac_sea_weight"))
                if key == "current_sea_weight" else entry.get(key)
            )) for entry in history]
            points = [(x, y) for x, y in points if x is not None and y is not None]
            if points:
                axis.plot(*zip(*points), label=label)
        axes[0, column].set_title(model+" O16: v4 feasible energy descent")
        axes[0, column].set_ylabel("E/A without CoM (MeV)")
        axes[1, column].set_ylabel("Full residual RMS (MeV)")
        axes[2, column].set_ylabel("Dimensionless constraint / sea weight")
        axes[2, column].set_yscale("symlog", linthresh=1e-20)
        axes[2, column].set_xlabel("v4 energy-update epoch (0 = initialization)")
        for axis in axes[:, column]:
            axis.grid(alpha=.25)
            if axis.get_legend_handles_labels()[0]:
                axis.legend(fontsize=8)
        if not history:
            axes[1, column].text(.5, .5, "No v4 history downloaded", transform=axes[1, column].transAxes, ha="center")
    fig.suptitle("O16 v4 trial — legacy versions use different objectives/discretizations")
    fig.tight_layout()
    fig.savefig(out/"v4_energy_constraints.png", dpi=180)
    fig.savefig(out/"v4_energy_constraints.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v4-root", type=Path)
    parser.add_argument("--v4-pka1", type=Path)
    parser.add_argument("--v4-pko2", type=Path)
    parser.add_argument("--v1-root", type=Path, default=PROJECT/"outputs/operator_remote_20261108/O16_snapshot")
    parser.add_argument("--v3-root", type=Path, default=PROJECT/"outputs/direct_v3_remote_O16_20261108")
    parser.add_argument("--reference-root", type=Path, default=PROJECT/"outputs/operator_fortran_reference_20261108/references")
    parser.add_argument("--out", type=Path, default=PROJECT/"outputs/operator_o16_v4_comparison_20261108")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    rows, histories, initializations = [], {}, {}
    for model in ("PKA1", "PKO2"):
        old, reference = old_rows(model, args.v1_root, args.v3_root, args.reference_root)
        directory = pick_run(args.v4_root, getattr(args, "v4_"+model.lower()), model)
        current, histories[model], initializations[model] = v4_rows(model, directory)
        for row in old+current:
            add_comparisons(row, reference)
            rows.append(row)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/"comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    notes = {
        "energy": "No CoM; positive decrease_from_feasible_initial means energy lowered. Seed is never the improvement baseline.",
        "reference_gap_reduction_fraction": "1 - abs(Eepoch-EFortran)/abs(Efeasible-EFortran); negative means worsening, absent if baseline gap is near zero.",
        "missing_stages": "Missing exact epochs remain blank; no interpolation or substitution of nearby epochs.",
        "residual": "v1 uses unweighted blocks; v3/v4 use magnetic-degeneracy weights. Discretizations/objectives differ; no direct residual improvement ratio.",
        "cost": "Cumulative normal/CG counts include initialization when recorded. Summed epoch seconds exclude initialization/export. Missing counts remain blank.",
        "initial_observables": "Rm/R/sea are not recorded in initialization.json; they remain blank unless separately supplied by the run. Post-restoration Cinf is never assigned to the seed.",
        "history_only": "Without final summary, latest recorded rows do not prove completed training or convergence.",
    }
    (args.out/"columns.json").write_text(json.dumps(notes, indent=2)+"\n")
    if not args.no_plot:
        make_plot(rows, histories, initializations, args.out)
    print(args.out/"comparison.csv")


if __name__ == "__main__":
    main()
