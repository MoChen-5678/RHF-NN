"""Compare downloaded O16 v3/v1 runs with independent no-CoM Fortran references.

This reads JSON/CSV only; it never loads checkpoints, evaluates RHF or trains.
Example: python scripts/compare_o16_versions.py --v3-root outputs/downloaded_v3 --plot
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
NOTES = [
    "All energies and radii exclude center-of-mass corrections.",
    "v1 fullR² = sum ||[H,P]||² / (2 sum Tr(P)); v3 fullR² = sum g||[H,P]||² / (2 sum g Tr(P)). These are different norms; no direct residual improvement ratio is asserted.",
    "v1 uses legacy quadrature; v3 uses the discretization recorded in its summary. Energy/radius agreement alone does not prove stationarity, continuum convergence or a ground state.",
    "Sea weight is the recorded current-field diagnostic. v1 used an uncertified branch selector; its tiny reported sea weight is not a new v3 branch certificate.",
    "Training seconds are summed recorded epoch times and exclude initialization/final export; Fortran seconds are its reported wall time. They are not equivalent end-to-end speed benchmarks.",
    "Fortran iteration residual is not a full commutator norm; missing fullR and constraint metrics remain blank.",
    "Summary observables describe the exported best state; completed epochs describe the full history.",
    "Fortran entries in the epochs column are SCF iterations, not neural-network epochs.",
]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def read_history(directory):
    path = directory / "history.csv"
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def number(value):
    if value is None or value == "":
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def base_row(model, version, directory):
    return dict(model=model, version=version, source=str(directory),
                energy_per_a_mev=None, delta_energy_per_a_kev=None,
                rms_matter_fm=None, delta_rms_matter_fm=None,
                full_residual_mev=None, residual_normalization=None,
                current_sea_weight=None, n_number_error=None, z_number_error=None,
                max_idempotency_error=None, epochs_completed=None, best_epoch=None,
                termination_status="pending_or_missing", convergence_verified=None,
                recorded_seconds=None, time_basis=None, discretization=None,
                fortran_iteration_residual=None, accepted_parameter_updates=None)


def training_row(model, version, directory):
    row = base_row(model, version, directory or "not supplied")
    row["residual_normalization"] = "unweighted blocks (v1)" if version == "v1" else "magnetic-degeneracy weighted (v3)"
    if directory is None:
        return row, []
    summary = read_json(directory / "summary.json")
    history = read_history(directory)
    if summary is None:
        return row, history
    if summary.get("functional", summary.get("nucleus", {}).get("model")) != model:
        raise ValueError(f"{directory}: functional does not match {model}")
    case = summary.get("nucleus", {})
    if case.get("z") != 8 or case.get("n") != 8:
        raise ValueError(f"{directory}: expected O16 (Z=N=8)")
    solver = summary.get("solver", "")
    if version not in solver:
        raise ValueError(f"{directory}: expected {version} summary, got {solver!r}")
    diagnostics = summary.get("diagnostics", {})
    config = summary.get("training_config", {})
    domain = summary.get("domain_certificate", {})
    epochs = [number(item.get("epoch")) for item in history]
    completed = int(max(value for value in epochs if value is not None)) if any(value is not None for value in epochs) else None
    durations = [number(item.get("seconds")) for item in history]
    duration = sum(durations) if durations and all(value is not None for value in durations) else None
    status = summary.get("termination_status")
    if status is None:
        if summary.get("convergence_verified"):
            status = "reported_converged"
        elif completed is not None and completed >= config.get("epochs", math.inf):
            status = "epoch_limit_inferred"
        else:
            status = "unverified_no_status"
    row.update(
        energy_per_a_mev=number(summary.get("energy_per_a_no_com_mev")),
        rms_matter_fm=number(diagnostics.get("rms_matter_no_com")),
        full_residual_mev=number(diagnostics.get("full_commutator_rms_mev")),
        current_sea_weight=number(domain.get("current_sea_weight", diagnostics.get("dirac_sea_weight"))),
        n_number_error=number(diagnostics.get("n_number_error")),
        z_number_error=number(diagnostics.get("z_number_error")),
        max_idempotency_error=number(diagnostics.get("max_idempotency_error")),
        epochs_completed=completed, best_epoch=summary.get("best_epoch"),
        termination_status=status, convergence_verified=summary.get("convergence_verified"),
        recorded_seconds=duration, time_basis="sum of recorded epoch seconds" if duration is not None else "not recorded",
        discretization=config.get("discretization", "legacy" if version == "v1" else None),
        accepted_parameter_updates=summary.get("solver_counts", {}).get("accepted_parameter_updates"),
    )
    return row, history


def reference_row(model, directory):
    row = base_row(model, "Fortran", directory)
    summary = read_json(directory / "summary.json")
    if summary is None:
        return row
    obs = summary["observables"]
    row.update(energy_per_a_mev=number(obs.get("e_per_A_no_com")),
               rms_matter_fm=number(obs.get("rms_matter_no_com")),
               epochs_completed=summary.get("iterations"),
               termination_status="SCF_converged" if summary.get("converged") else "SCF_not_converged",
               convergence_verified=summary.get("converged"),
               recorded_seconds=number(summary.get("wall_seconds")),
               time_basis="reported Fortran wall seconds", discretization="Core reference",
               fortran_iteration_residual=number(summary.get("residual")))
    return row


def find_v3(root, model):
    if root is None or not root.exists():
        return None
    matches = []
    for path in sorted(root.rglob("summary.json")):
        summary = read_json(path)
        case = summary.get("nucleus", {})
        if "v3" in summary.get("solver", "") and summary.get("functional") == model and case.get("z") == 8 and case.get("n") == 8:
            matches.append(path.parent)
    if len(matches) > 1:
        raise ValueError(f"Multiple {model} v3 runs found; select --v3-{model.lower()}: {matches}")
    return matches[0] if matches else None


def formatted(value, scientific=False):
    if value is None:
        return "—"
    return f"{value:.3e}" if scientific else f"{value:.6f}"


def write_report(rows, out):
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(json.dumps({"notes": NOTES, "rows": rows}, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# O16 version comparison", "", "| Model | Version | E/A (MeV) | Rm (fm) | fullR (MeV) | Sea weight | N / Z error | Idempotency error | Epochs / best | Status | Recorded seconds |",
             "|---|---|---:|---:|---:|---:|---|---:|---|---|---:|"]
    for row in rows:
        fields = [row["model"], row["version"], formatted(row["energy_per_a_mev"]), formatted(row["rms_matter_fm"]),
                  formatted(row["full_residual_mev"]), formatted(row["current_sea_weight"], True),
                  formatted(row["n_number_error"], True)+" / "+formatted(row["z_number_error"], True),
                  formatted(row["max_idempotency_error"], True),
                  str(row["epochs_completed"] if row["epochs_completed"] is not None else "—")+" / "+str(row["best_epoch"] if row["best_epoch"] is not None else "—"),
                  row["termination_status"], formatted(row["recorded_seconds"])]
        lines.append("| "+" | ".join(fields)+" |")
    lines += ["", "**fullR normalization differs between v1 and v3; do not interpret their ratio as a convergence improvement.**", ""]
    lines += ["- "+note for note in NOTES]
    lines += ["", "Fortran iteration residuals: "+", ".join(f"{row['model']} {formatted(row['fortran_iteration_residual'], True)}" for row in rows if row["version"] == "Fortran")+"."]
    (out / "comparison.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def plot_history(rows, histories, out):
    import os
    os.environ.setdefault("MPLCONFIGDIR", str(out / ".matplotlib-cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex="col")
    for column, model in enumerate(("PKA1", "PKO2")):
        positive_residuals = []
        reference = next(row for row in rows if row["model"] == model and row["version"] == "Fortran")
        if reference["energy_per_a_mev"] is not None:
            axes[0, column].axhline(reference["energy_per_a_mev"], color="black", ls=":", label="Fortran reference")
        for version in ("v1", "v3"):
            history = histories.get((model, version), [])
            for axis, key in ((axes[0, column], "energy_per_a_no_com_mev"), (axes[1, column], "full_commutator_rms_mev")):
                points = [(number(row.get("epoch")), number(row.get(key))) for row in history]
                points = [(x, y) for x, y in points if x is not None and y is not None]
                if points:
                    label = version if key.startswith("energy") else version+(" (unweighted)" if version == "v1" else " (g-weighted)")
                    axis.plot(*zip(*points), label=label)
                    if key == "full_commutator_rms_mev":
                        positive_residuals.extend(y for _, y in points if y > 0)
        axes[0, column].set_title(model+" O16")
        axes[0, column].set_ylabel("E/A, no CoM (MeV)")
        axes[1, column].set_ylabel("Full commutator RMS (MeV)")
        if positive_residuals and max(positive_residuals)/min(positive_residuals) >= 20:
            axes[1, column].set_yscale("symlog", linthresh=1e-8)
        axes[1, column].set_xlabel("Recorded epoch")
        for axis in axes[:, column]:
            axis.grid(alpha=.25)
            axis.legend()
    fig.suptitle("O16 recorded histories — residual normalizations differ")
    fig.tight_layout()
    fig.savefig(out / "history_comparison.png", dpi=180)
    fig.savefig(out / "history_comparison.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v3-root", type=Path)
    parser.add_argument("--v3-pka1", type=Path)
    parser.add_argument("--v3-pko2", type=Path)
    parser.add_argument("--v1-root", type=Path, default=PROJECT / "outputs/operator_remote_20261108/O16_snapshot")
    parser.add_argument("--reference-root", type=Path, default=PROJECT / "outputs/operator_fortran_reference_20261108/references")
    parser.add_argument("--out", type=Path, default=PROJECT / "outputs/operator_o16_version_comparison_20261108")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    rows, histories = [], {}
    for model in ("PKA1", "PKO2"):
        reference = reference_row(model, args.reference_root/model/"O16")
        rows.append(reference)
        selected = getattr(args, "v3_"+model.lower()) or find_v3(args.v3_root, model)
        for version, directory in (("v1", args.v1_root/model), ("v3", selected)):
            row, history = training_row(model, version, directory)
            if row["energy_per_a_mev"] is not None and reference["energy_per_a_mev"] is not None:
                row["delta_energy_per_a_kev"] = 1000*(row["energy_per_a_mev"]-reference["energy_per_a_mev"])
            if row["rms_matter_fm"] is not None and reference["rms_matter_fm"] is not None:
                row["delta_rms_matter_fm"] = row["rms_matter_fm"]-reference["rms_matter_fm"]
            rows.append(row)
            histories[model, version] = history
    write_report(rows, args.out)
    if args.plot:
        plot_history(rows, histories, args.out)
    print(args.out / "comparison.md")


if __name__ == "__main__":
    main()
