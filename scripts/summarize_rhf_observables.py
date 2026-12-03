"""Summarize saved NN/Core observables, without training or altering states.

Hartree/Fock comparisons use energy components. Local field errors include
rearrangement; nonlocal density errors are not Fock-operator errors.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path

import numpy as np

NUCLEI = ('O16', 'Ca40', 'Ca48', 'Sn132', 'Pb208')
MODELS = ('PKA1', 'PKO2')


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def finite(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def difference(left, right):
    return left-right if left is not None and right is not None else None


def stats(values):
    values = np.array([value for value in values if value is not None], dtype=float)
    if not values.size:
        return dict(count=0, mae=None, rmse=None, max_abs=None, mean_signed=None)
    return dict(count=int(values.size), mae=float(np.abs(values).mean()),
                rmse=float(np.sqrt(np.mean(values**2))),
                max_abs=float(np.abs(values).max()), mean_signed=float(values.mean()))


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def fields_metrics(directory, comparison):
    result = {'local_field_grid_scope': 'unavailable'}
    path = directory/'core/local_s_v_comparison.npz'
    if path.is_file():
        with np.load(path) as source:
            errors, references = [], []
            result['local_field_grid_scope'] = 'all interior radial nodes [1:-1], unweighted'
            for name in ('S_n', 'S_p', 'V_n', 'V_p'):
                nn = np.asarray(source['dpl_'+name], dtype=float)[1:-1]
                ref = np.asarray(source['core_'+name], dtype=float)[1:-1]
                delta = nn-ref
                if not np.isfinite(delta).all() or not np.isfinite(ref).all():
                    raise ValueError(f'{path}: nonfinite {name} comparison')
                result[name+'_rmse_mev'] = float(np.sqrt(np.mean(delta**2)))
                result[name+'_mae_mev'] = float(np.mean(np.abs(delta)))
                result[name+'_max_abs_mev'] = float(np.max(np.abs(delta)))
                errors.append(delta); references.append(ref)
            delta, reference = np.concatenate(errors), np.concatenate(references)
            result['local_direct_rearrangement_pooled_rmse_mev'] = float(np.sqrt(np.mean(delta**2)))
            result['local_direct_rearrangement_relative_l2_percent'] = (
                100*float(np.linalg.norm(delta)/np.linalg.norm(reference))
                if np.linalg.norm(reference) else None)
            for sign, coefficient in (('plus', 1), ('minus', -1)):
                parts = []
                for particle in ('n', 'p'):
                    nn = source['dpl_V_'+particle] + coefficient*source['dpl_S_'+particle]
                    ref = source['core_V_'+particle] + coefficient*source['core_S_'+particle]
                    parts.append(np.asarray(nn-ref)[1:-1])
                delta = np.concatenate(parts)
                result['sigma_'+sign+'_reference_rmse_mev'] = float(np.sqrt(np.mean(delta**2)))
                result['sigma_'+sign+'_reference_max_abs_mev'] = float(np.abs(delta).max())
    else:
        saved = comparison.get('differences', {}).get('local_direct_rearrangement', {})
        for name in ('S_n', 'S_p', 'V_n', 'V_p'):
            result[name+'_rmse_mev'] = finite(saved.get(name, {}).get('rmse_mev'))
            result[name+'_mae_mev'] = finite(saved.get(name, {}).get('mae_mev'))
        if saved:
            result['local_field_grid_scope'] = 'saved Core comparison [1:], includes outer endpoint'
    return result


def case_rows(root, model, nucleus):
    directory = root/(model+'_'+nucleus)
    summary = read_json(directory/'summary.json')
    comparison = read_json(directory/'core/detailed_comparison.json')
    core = comparison.get('core', {})
    diagnostic = summary.get('diagnostics', {})
    convergence = summary.get('convergence') or {}
    timing = summary.get('timing') or {}
    state = summary.get('termination_status', 'missing_summary')
    if summary and summary.get('functional', '').upper() != model:
        raise ValueError(f'{directory}: functional mismatch')
    if comparison and (comparison.get('case', {}).get('model') != model or
                       comparison.get('case', {}).get('a') != int(''.join(filter(str.isdigit, nucleus)))):
        raise ValueError(f'{directory}: reference case mismatch')
    row = dict(model=model, nucleus=nucleus, status=state,
               exported_epoch=summary.get('exported_epoch'),
               sigma_converged=convergence.get('converged'),
               sigma_threshold_kev=convergence.get('threshold_kev'),
               sigma_window_change_kev=convergence.get('final_change_kev'),
               core_converged=comparison.get('core_converged'),
               core_final_residual=finite(comparison.get('core_final_residual')),
               core_iterations=comparison.get('core_iterations'),
               center_of_mass_correction=False)
    core_history = directory/'core/core_history.csv'
    core_tail = []
    if core_history.is_file():
        with core_history.open(encoding='utf-8-sig') as handle:
            core_tail = [finite(entry.get('energy_per_a_no_com_mev'))
                         for entry in list(csv.DictReader(handle))[-10:]]
    valid_tail = len(core_tail) >= 2 and all(value is not None for value in core_tail)
    row['core_tail_energy_sample_count'] = len(core_tail)
    row['core_last10_energy_per_a_range_kev'] = (1000*(max(core_tail)-min(core_tail)) if valid_tail else None)
    row['core_last_step_energy_per_a_change_kev'] = (1000*abs(core_tail[-1]-core_tail[-2]) if valid_tail else None)
    mappings = (
        ('energy_per_a', 'energy_per_a_no_com_mev', 'e_per_A_no_com', 'mev'),
        ('energy_total', 'energy_total_no_com_mev', 'e_total_no_com', 'mev'),
        ('charge_radius', 'charge_radius_no_com', 'charge_radius_no_com', 'fm'),
        ('matter_rms_radius', 'rms_matter_no_com', 'rms_matter_no_com', 'fm'),
        ('neutron_rms_radius', 'rms_n_no_com', 'rms_n_no_com', 'fm'),
        ('proton_rms_radius', 'rms_p_no_com', 'rms_p_no_com', 'fm'))
    for label, key, reference_key, unit in mappings:
        nn = finite(summary.get(key) if label.startswith('energy') else diagnostic.get(key))
        ref = finite(core.get(reference_key))
        row[f'{label}_nn_{unit}'] = nn
        row[f'{label}_core_{unit}'] = ref
        row[f'{label}_delta_{unit}'] = difference(nn, ref)
    for label in ('energy_per_a', 'energy_total'):
        value = row[f'{label}_delta_mev']
        row[f'{label}_delta_kev'] = 1000*value if value is not None else None
    row.update(projected_stationarity_rms_mev=finite(diagnostic.get('projected_stationarity_rms_mev')),
               training_wall_seconds=finite(timing.get('training_wall_seconds')),
               recorded_compute_seconds=finite(timing.get('recorded_state_seconds')),
               fortran_solve_seconds=finite(comparison.get('core_solve_seconds')),
               source=str(directory))
    hf = {key: row[key] for key in ('model', 'nucleus', 'status', 'exported_epoch', 'sigma_converged')}
    terms = summary.get('energy_terms_mev', {})
    mass_number = int(''.join(filter(str.isdigit, nucleus)))
    for label, key, refkey in (('hartree', 'E_direct', 'e_dir'),
                               ('fock', 'E_fock', 'e_exc'),
                               ('kinetic', 'E_kinetic', 'e_kin')):
        nn, ref = finite(terms.get(key)), finite(core.get(refkey))
        delta = difference(nn, ref)
        hf[f'{label}_energy_nn_mev'] = nn
        hf[f'{label}_energy_core_mev'] = ref
        hf[f'{label}_energy_delta_mev'] = delta
        hf[f'{label}_energy_abs_error_mev'] = abs(delta) if delta is not None else None
        hf[f'{label}_energy_relative_error_percent'] = 100*delta/abs(ref) if delta is not None and ref else None
        hf[f'{label}_energy_per_a_nn_mev'] = nn/mass_number if nn is not None else None
        hf[f'{label}_energy_per_a_core_mev'] = ref/mass_number if ref is not None else None
        hf[f'{label}_energy_per_a_delta_kev'] = 1000*delta/mass_number if delta is not None else None
    hf.update(fields_metrics(directory, comparison))
    nonlocal_r = comparison.get('differences', {}).get('nonlocal_density_R', {})
    hf['nonlocal_density_R_rmse_fm_inverse'] = finite(nonlocal_r.get('aggregate_rmse_fm_inverse'))
    hf['nonlocal_density_R_relative_l2_percent'] = finite(nonlocal_r.get('aggregate_relative_l2_percent'))
    hf['hartree_component_projected_residual_rms_mev'] = finite(diagnostic.get('direct_projected_residual_rms_mev'))
    hf['fock_component_projected_residual_rms_mev'] = finite(diagnostic.get('fock_projected_residual_rms_mev'))
    hf['fock_operator_reference_rmse_mev'] = None
    hf['fock_operator_comparison_status'] = 'not_evaluated_in_this_report'
    complete = bool(summary and comparison and all(row.get(key) is not None for key in (
        'charge_radius_nn_fm', 'charge_radius_core_fm', 'matter_rms_radius_nn_fm',
        'matter_rms_radius_core_fm', 'energy_per_a_delta_mev'))
        and all(hf.get(key) is not None for key in ('hartree_energy_delta_mev', 'fock_energy_delta_mev')))
    row['comparison_available'] = complete
    return row, hf


def plot(rows, hf_rows, out):
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/rhf-observables-matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    panels = ((rows, 'charge_radius_delta_fm', 'Charge radius: NN - Core (fm)'),
              (rows, 'matter_rms_radius_delta_fm', 'Matter RMS radius: NN - Core (fm)'),
              (hf_rows, 'hartree_energy_delta_mev', 'Hartree energy: NN - Core (MeV)'),
              (hf_rows, 'fock_energy_delta_mev', 'Fock energy: NN - Core (MeV)'))
    for axis, (data, key, label) in zip(axes.flat, panels):
        for model, marker in zip(MODELS, ('o', 's')):
            subset = [row for row in data if row['model'] == model and row.get(key) is not None]
            if subset:
                axis.plot([NUCLEI.index(row['nucleus']) for row in subset],
                          [row[key] for row in subset], marker=marker, label=model)
        axis.axhline(0, color='black', lw=.8)
        axis.set_xticks(range(len(NUCLEI)), NUCLEI)
        axis.set_ylabel(label)
        axis.grid(alpha=.25)
        if axis.lines and len(axis.lines) > 1:
            axis.legend()
    fig.suptitle('Saved neural states vs independent Core; without center-of-mass correction')
    fig.savefig(out/'observables_errors.png', dpi=180)
    fig.savefig(out/'observables_errors.pdf')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('outputs/final_observables_20261108'))
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    out = args.out or args.root/'comparison'
    out.mkdir(parents=True, exist_ok=True)
    rows, hf_rows = [], []
    for nucleus in NUCLEI:
        for model in MODELS:
            row, hf = case_rows(args.root, model, nucleus)
            rows.append(row); hf_rows.append(hf)
    definitions = {
        'difference': 'NN minus independent saved Core result; reference convergence is reported separately; no center-of-mass correction',
        'aggregate': 'Unweighted over available nuclei in each model: MAE=mean(abs(delta)); RMSE=sqrt(mean(delta^2)); counts explicit; includes user-stopped NN states and any explicitly flagged nonconverged references',
        'hartree_energy': 'NN energy_terms_mev.E_direct versus Core e_dir; sum of direct meson/Coulomb/tensor channels',
        'fock_energy': 'NN energy_terms_mev.E_fock versus Core e_exc; sum of all exchange channels',
        'rearrangement': 'Rearrangement is included in the local self-energy comparison; E_rearr_diagnostic is not added to total energy',
        'local_fields': 'S_n,S_p,V_n,V_p include direct terms and rearrangement; NPZ uses all interior nodes [1:-1] equally; JSON fallback scope is recorded per row',
        'local_fields_are_not': 'Pure Hartree-only operator errors; V contains Fock rearrangement',
        'nonlocal_density_R': 'Separate density-matrix error in GG/GF/FG/FF blocks, not a Fock-operator error',
        'component_projected_residuals': 'NN-only projected component actions; kinetic/direct/Fock terms cancel in the total equation, so individual components need not vanish',
        'fock_operator_reference_rmse': 'Not evaluated in this report: a raw Core channel export exists, but its quadrature/scaling map to the NN discrete matrix was not validated here',
        'training_time': 'Cumulative active training wall, possibly including the prior 1 keV stage; not time-to-convergence from a fresh 10 keV run',
        'reference_energy_tail': 'Range of the final up-to-ten recorded Core E/A values; observed numerical stability only, not a convergence certificate or bound on reference error',
    }
    data_complete = all(row['comparison_available'] for row in rows)
    references_converged = all(row['core_converged'] is True for row in rows)
    aggregate = {'complete': data_complete and references_converged,
                 'complete_scope': 'All ten comparisons available and all reference convergence tests passed',
                 'all_data_available': data_complete,
                 'all_references_converged': references_converged,
                 'expected_cases': 10, 'available_cases': sum(row['comparison_available'] for row in rows),
                 'reference_status': [{key: row[key] for key in (
                     'model', 'nucleus', 'core_converged', 'core_final_residual', 'core_iterations',
                     'core_tail_energy_sample_count', 'core_last10_energy_per_a_range_kev',
                     'core_last_step_energy_per_a_change_kev')} for row in rows],
                 'definitions': definitions, 'by_model': {}}
    for model in (*MODELS, 'all'):
        selected = [r for r in rows if model == 'all' or r['model'] == model]
        hf = [r for r in hf_rows if model == 'all' or r['model'] == model]
        aggregate['by_model'][model] = {
            **{key: stats([r[key] for r in selected]) for key in (
                'charge_radius_delta_fm', 'matter_rms_radius_delta_fm', 'energy_per_a_delta_kev', 'energy_total_delta_mev')},
            **{key: stats([r[key] for r in hf]) for key in (
                'hartree_energy_delta_mev', 'fock_energy_delta_mev', 'kinetic_energy_delta_mev',
                'hartree_energy_per_a_delta_kev', 'fock_energy_per_a_delta_kev', 'kinetic_energy_per_a_delta_kev')}}
    write_csv(out/'observables.csv', rows)
    write_csv(out/'hartree_fock.csv', hf_rows)
    (out/'aggregate_metrics.json').write_text(json.dumps(aggregate, indent=2, allow_nan=False)+'\n')
    plot(rows, hf_rows, out)
    print(json.dumps({'complete': aggregate['complete'], 'available_cases': aggregate['available_cases'],
                      'output': str(out)}, indent=2))


if __name__ == '__main__':
    main()
