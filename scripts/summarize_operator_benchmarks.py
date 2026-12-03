"""Summarize downloaded operator-RHF runs and independent Fortran comparisons."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path


def summarize(root: Path) -> list[dict]:
    rows = []
    for path in sorted(root.glob('full_*/summary.json')):
        run = json.loads(path.read_text())
        history_path = path.parent / 'history.csv'
        with history_path.open() as handle:
            history = list(csv.DictReader(handle))
        comparison_path = path.parent / 'core/detailed_comparison.json'
        comparison = json.loads(comparison_path.read_text()) if comparison_path.exists() else {}
        differences = comparison.get('differences', {})
        diagnostics = run['diagnostics']
        rows.append({
            'run': path.parent.name,
            'epochs_completed': int(history[-1]['epoch']) if history else 0,
            'best_epoch': run['best_epoch'],
            'energy_per_a_mev': run['energy_per_a_no_com_mev'],
            'delta_energy_per_a_kev': differences.get('energy_per_a_no_com_mev', float('nan')) * 1000,
            'delta_radius_fm': differences.get('rms_matter_no_com_fm', float('nan')),
            'density_relative_l2_percent': differences.get('nonlocal_density_R', {}).get('aggregate_relative_l2_percent', float('nan')),
            'stationarity_mev': diagnostics.get('full_commutator_rms_mev', diagnostics.get('projected_stationarity_rms_mev', float('nan'))),
            'full_commutator_mev': diagnostics['full_commutator_rms_mev'],
            'current_field_sea_weight': diagnostics['dirac_sea_weight'],
            'particle_number_error': max(diagnostics['n_number_error'], diagnostics['z_number_error']),
            'idempotency_error': diagnostics['max_idempotency_error'],
            'fortran_residual': comparison.get('core_final_residual', float('nan')),
            'convergence_verified': run.get('convergence_verified', False),
            'stationary_solution_verified': run.get('stationary_solution_verified', False),
            'ground_state_verified': run.get('ground_state_verified', False),
            'discretization': run.get('training_config', {}).get('discretization', 'legacy'),
        })
    if rows:
        with (root / 'comparison.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.directory), indent=2, ensure_ascii=False))
