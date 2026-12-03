#!/usr/bin/env python3
"""Check the rotation-invariant level selection against the archived labels.

For every saved result the occupied levels are reselected with the
occupied-space weight ||Q_occ^T u_i||^2 (ascending energy within a block) and
compared with the archived column-matched levels; also reports the Ca48
neutron 1d3/2 - 1d5/2 spin-orbit splitting of the neural and reference spectra.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from dpl_rhf.cli.compare_rhf_core1204 import _dpl_levels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dirs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report, totals = [], {"levels": 0, "label_changes": 0, "min_selected": 1.0, "max_unselected": 0.0}
    splittings = {}
    for result_dir in args.result_dirs:
        archived = {(r["species"], int(r["kappa"]), int(r["principal"])): r
                    for r in csv.DictReader((result_dir / "core" / "single_particle_levels.csv").open())}
        new = {(r["species"], r["kappa"], r["principal"]): r for r in _dpl_levels(result_dir, "occupied_weight")}
        changes, deltas_old, deltas_new = 0, [], []
        for key, old in archived.items():
            row = new.get(key)
            if row is None or abs(row["dpl_energy_mev"] - float(old["dpl_energy_mev"])) > 1e-9:
                changes += 1
            core = float(old["core_energy_mev"])
            deltas_old.append(float(old["dpl_energy_mev"]) - core)
            if row is not None:
                deltas_new.append(row["dpl_energy_mev"] - core)
        selected = [r["occupied_weight"] for r in new.values()]
        unselected = [r["max_unselected_weight"] for r in new.values()]
        entry = {
            "result": result_dir.name, "levels": len(archived), "label_changes": changes,
            "mae_archived_mev": float(np.mean(np.abs(deltas_old))),
            "mae_reselected_mev": float(np.mean(np.abs(deltas_new))) if deltas_new else None,
            "min_selected_weight": float(min(selected)), "max_unselected_weight": float(max(unselected)),
        }
        report.append(entry)
        totals["levels"] += entry["levels"]
        totals["label_changes"] += changes
        totals["min_selected"] = min(totals["min_selected"], entry["min_selected_weight"])
        totals["max_unselected"] = max(totals["max_unselected"], entry["max_unselected_weight"])
        summary = json.loads((result_dir / "summary.json").read_text())
        if summary["nucleus"]["z"] == 20 and summary["nucleus"]["n"] == 28:
            d32, d52 = ("n", 2, 1), ("n", -3, 1)
            if d32 in archived and d52 in archived:
                splittings[summary["functional"]] = {
                    "neural_mev": float(archived[d32]["dpl_energy_mev"]) - float(archived[d52]["dpl_energy_mev"]),
                    "reference_mev": float(archived[d32]["core_energy_mev"]) - float(archived[d52]["core_energy_mev"]),
                }
    for values in splittings.values():
        values["difference_mev"] = values["neural_mev"] - values["reference_mev"]
    output = {"per_result": report, "totals": totals,
              "Ca48_neutron_1d3/2-1d5/2_splitting": splittings}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "level_selection_check.json").write_text(json.dumps(output, indent=2))
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
