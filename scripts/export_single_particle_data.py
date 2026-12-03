"""Postprocess saved RHF states; no training updates."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import re
import numpy as np


def export(result, core_dir, out, reference_dir=None):
    from dpl_rhf.cli.compare_rhf_core1204 import _run_core
    from dpl_rhf.backends.base import NucleusCase
    out.mkdir(parents=True, exist_ok=True)
    summary = json.loads((result/'summary.json').read_text())
    previous = json.loads((result/'core/detailed_comparison.json').read_text())
    nucleus = summary['nucleus']
    if reference_dir is None:
        core, history = _run_core(NucleusCase(summary['functional'], nucleus['z'], nucleus['n'], nucleus['a']), str(core_dir), 1e-10, previous['core_iterations'])
        waves = core.wavefunctions()
        iterations, residual = len(history), history[-1]['residual']
        reference_energy = core.energy().e_total_no_com
    else:
        cached = json.loads((reference_dir/'core/detailed_comparison.json').read_text())
        assert cached['case'] == previous['case']
        assert cached['core_iterations'] == previous['core_iterations']
        reference_energy = cached['core']['e_total_no_com']
        assert abs(reference_energy-previous['core']['e_total_no_com']) < 1e-6
        with np.load(reference_dir/'single_particle/core_wavefunctions.npz') as archive:
            waves = {key: archive[key].copy() for key in archive.files}
        iterations, residual = cached['core_iterations'], cached['core_final_residual']
    np.savez_compressed(out/'core_wavefunctions.npz', **waves)
    reference = {}
    for i, occ in enumerate(waves['occupancy']):
        if occ <= 1e-10:
            continue
        match = re.search(r'\.(\d+)[a-z]', str(waves['name'][i]).lower())
        principal = int(match.group(1)) if match else int(waves['n'][i])
        key = (str(waves['species'][i]), int(waves['kappa'][i]), principal)
        assert key not in reference
        reference[key] = i
    factors = np.load(result/'density_matrix_factors.npz')
    matrices = np.load(result/'nonlocal_hamiltonians.npz')
    r = factors['r']; h = float(r[2]-r[1]); interior = len(r)-2
    assert np.allclose(r, waves['r'], atol=1e-10)
    old = {(x['species'], int(x['kappa']), int(x['principal'])): x for x in csv.DictReader((result/'core/single_particle_levels.csv').open())}
    rows, arrays = [], {'r': r}
    block_ids = sorted({k.split('_')[1] for k in factors.files if k.startswith('block_')})
    for bid in block_ids:
        p = f'block_{bid}'
        species = 'n' if float(factors[p+'_species_sign']) > 0 else 'p'
        kappa = int(factors[p+'_kappa'])
        principals = factors[p+'_principals'].astype(int)
        occupations = factors[p+'_occupations']
        q = factors[p+'_factors']
        H = matrices[f'h_total_{species}_kappa_{kappa:+d}']
        assert np.allclose(q.T@q, np.eye(q.shape[1]), atol=1e-8)
        # A unitary rotation preserves the occupied density only for equal occupations.
        assert np.allclose(occupations, occupations[0])
        energies, rotation = np.linalg.eigh(q.T@H@q)
        canonical = q@rotation
        eigenvalues, eigenvectors = np.linalg.eigh(H)
        ranking = np.argsort(np.abs(eigenvectors.T@q), axis=0)[::-1]
        used = set()
        principal_rank = {int(principals[i]): rank for rank, i in enumerate(np.argsort(principals))}
        for j, principal in enumerate(principals):
            selected = next(int(v) for v in ranking[:,j] if int(v) not in used)
            used.add(selected)
            if occupations[j] <= 1e-10:
                continue
            key = (species, kappa, int(principal))
            i = reference[key]; prior = old[key]
            assert abs(eigenvalues[selected]-float(prior['dpl_energy_mev'])) < 1e-7
            assert abs(float(waves['energy'][i])-float(prior['core_energy_mev'])) < 1e-6
            c = canonical[:,principal_rank[int(principal)]]
            ref = np.concatenate([waves['G'][i,1:-1], waves['F'][i,1:-1]])
            tag = f'state_{len(rows):03d}'
            for label, vector in [('nn_canonical',c),('nn_h_eigenstate',eigenvectors[:,selected]),('nn_raw_factor',q[:,j])]:
                radial = vector/np.sqrt(h)
                phase = -1 if float(radial@ref) < 0 else 1
                full = np.zeros((2,len(r)))
                full[:,1:-1] = (phase*radial).reshape(2,interior)
                arrays[tag+'_'+label] = full
            arrays[tag+'_core'] = np.stack([waves['G'][i], waves['F'][i]])
            ng = arrays[tag+'_nn_canonical'][:,1:-1].ravel()
            overlap = h*float(ng@ref)
            row = dict(state=tag, species=species, kappa=kappa, principal=int(principal), occupation=float(occupations[j]),
                core_name=str(waves['name'][i]), nn_h_energy_mev=float(eigenvalues[selected]),
                nn_canonical_energy_mev=float(energies[principal_rank[int(principal)]]), core_energy_mev=float(waves['energy'][i]),
                h_energy_delta_mev=float(eigenvalues[selected]-waves['energy'][i]),
                canonical_energy_delta_mev=float(energies[principal_rank[int(principal)]]-waves['energy'][i]),
                canonical_core_normalized_overlap=overlap/(np.sqrt(h*float(ng@ng))*np.sqrt(h*float(ref@ref))),
                canonical_core_relative_l2_percent=100*float(np.linalg.norm(ng-ref)/np.linalg.norm(ref)))
            rows.append(row)
    assert len(rows) == len(old) == len(reference)
    with (out/'levels_and_wavefunction_metrics.csv').open('w', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    np.savez_compressed(out/'matched_wavefunctions.npz', **arrays)
    (out/'provenance.json').write_text(json.dumps(dict(source=str(result), optimizer_updates=0,
        reference_iterations=iterations, reference_residual=residual,
        reference_converged=abs(residual)<=1e-10,
        reused_reference_directory=str(reference_dir) if reference_dir else None,
        core_energy_reproduction_delta_mev=reference_energy-previous['core']['e_total_no_com'],
        matched_occupied_levels=len(rows),
        wavefunction_definition='Radial G,F with integral (G^2+F^2) dr=1. NN factors divided by sqrt(h); interior discrete norm. Endpoints padded with zero.',
        canonical_definition='Diagonalize Q^T H Q in each equally occupied species/kappa block; increasing energies matched to increasing radial principal n. Rotation preserves saved density.',
        spectral_definition='Full saved NN H eigenstates selected by overlap with original factors, exactly reproducing previous comparison CSV. These are postprocessing eigenstates, not network factors.',
        phase_definition='One common sign for G and F chosen by positive combined overlap with Core; no amplitude rescaling.'), indent=2))
    print(json.dumps(dict(case=result.name, states=len(rows), done=True)), flush=True)

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--result',type=Path,required=True);p.add_argument('--core-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--reference-dir',type=Path,help='Reuse a matching previously exported Core reference; levels and grid must agree.')
    a=p.parse_args();export(a.result,a.core_dir,a.out,a.reference_dir)
