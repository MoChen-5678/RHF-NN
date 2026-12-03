"""Plot occupied RHF radial spinors and summarize matched level errors."""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
import numpy as np
os.environ.setdefault('MPLCONFIGDIR', '/tmp/rhf-single-particle-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

NUCLEI = ['O16','Ca40','Ca48','Sn132','Pb208']


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def label(row):
    k=int(row['kappa']); l=k if k>0 else -k-1
    return f"{int(row['principal'])}{'spdfghiklmno'[l]}{2*abs(k)-1}/2"


def make_plots(root, reuse_plots=False):
    all_metrics, all_levels = [], []
    comparison=root/'comparison';comparison.mkdir(exist_ok=True)
    for nucleus in NUCLEI:
        for model in ['PKA1','PKO2']:
            case=model+'_'+nucleus; out=root/case/'single_particle'
            rows=list(csv.DictReader((out/'levels_and_wavefunction_metrics.csv').open()))
            provenance=json.loads((out/'provenance.json').read_text())
            summary=json.loads((root/case/'summary.json').read_text())
            arrays=np.load(out/'matched_wavefunctions.npz');r=arrays['r']
            for row in rows:
                all_levels.append(dict(model=model,nucleus=nucleus,**row))
            for species in ['n','p','all']:
                chosen=[x for x in rows if species=='all' or x['species']==species]
                de=np.array([float(x['h_energy_delta_mev']) for x in chosen])
                dc=np.array([float(x['canonical_energy_delta_mev']) for x in chosen])
                weights=np.array([2*abs(int(x['kappa']))*float(x['occupation']) for x in chosen])
                all_metrics.append(dict(model=model,nucleus=nucleus,species=species,occupied_level_count=len(chosen),
                    h_level_mae_mev=float(np.mean(abs(de))),h_level_rmse_mev=float(np.sqrt(np.mean(de**2))),
                    h_level_max_abs_mev=float(max(abs(de))),h_level_degeneracy_weighted_mae_mev=float(np.average(abs(de),weights=weights)),
                    canonical_level_mae_mev=float(np.mean(abs(dc))),canonical_level_rmse_mev=float(np.sqrt(np.mean(dc**2))),
                    reference_converged=provenance['reference_converged'],
                    nn_status=summary.get('termination_status',summary.get('convergence',{}).get('reason','see summary'))))
            if reuse_plots and all((out/name).is_file() for name in
                                  ['wavefunctions.pdf', 'radial_wavefunctions.csv',
                                   'single_particle_energies.pdf']):
                continue
            # Per nucleus: PDF contains every occupied neutron/proton level, 4 states/page.
            with PdfPages(out/'wavefunctions.pdf') as pdf:
                for species in ['n','p']:
                    chosen=sorted([x for x in rows if x['species']==species],key=lambda x: float(x['core_energy_mev']))
                    for start in range(0,len(chosen),4):
                        group=chosen[start:start+4]
                        fig,axes=plt.subplots(len(group),2,figsize=(10,2.25*len(group)+1),squeeze=False)
                        for i,row in enumerate(group):
                            tag=row['state']
                            for j,component in enumerate(['G','F']):
                                ax=axes[i,j]
                                ax.plot(r,arrays[tag+'_nn_canonical'][j],label='NN occupied canonical',color='#1f77b4',lw=1.6)
                                ax.plot(r,arrays[tag+'_core'][j],label='Fortran',color='black',ls='--',lw=1.2)
                                ax.plot(r,arrays[tag+'_nn_h_eigenstate'][j],label='NN H eigenstate (postprocess)',color='#d87c22',ls=':',lw=1.3)
                                ax.set_title(f"{label(row)}  {component}(r)",fontsize=10)
                                ax.set(xlabel='r (fm)',ylabel=r'$\mathrm{fm}^{-1/2}$')
                                ax.grid(alpha=.2)
                                if i==0 and j==0: ax.legend(fontsize=7,loc='best')
                        reference_note='' if provenance['reference_converged'] else '; Core iteration cap reached'
                        fig.suptitle(f"{case}: {'neutron' if species=='n' else 'proton'} occupied radial spinors{reference_note}",fontsize=11)
                        fig.tight_layout(rect=(0,0,1,.96))
                        pdf.savefig(fig)
                        fig.savefig(out/f'wavefunctions_{species}_{start//4+1:02d}.png',dpi=160)
                        plt.close(fig)
            # Machine-readable full radial profiles, including raw trained factors.
            radial_rows=[]
            for row in rows:
                tag=row['state']
                for i,rr in enumerate(r):
                    record=dict(species=row['species'],kappa=row['kappa'],principal=row['principal'],r_fm=float(rr))
                    for kind in ['nn_canonical','nn_h_eigenstate','nn_raw_factor','core']:
                        for j,c in enumerate(['G','F']): record[kind+'_'+c]=float(arrays[tag+'_'+kind][j,i])
                    radial_rows.append(record)
            write_csv(out/'radial_wavefunctions.csv',radial_rows)
            fig,axes=plt.subplots(2,1,figsize=(max(10,len(rows)*.25),7))
            for ax,species in zip(axes,['n','p']):
                chosen=sorted([x for x in rows if x['species']==species],key=lambda x: float(x['core_energy_mev']))
                x=np.arange(len(chosen))
                ax.plot(x,[float(v['core_energy_mev']) for v in chosen],'k_',ms=14,label='Fortran')
                ax.plot(x,[float(v['nn_h_energy_mev']) for v in chosen],'o',ms=4,label='NN H eigenvalue')
                ax.plot(x,[float(v['nn_canonical_energy_mev']) for v in chosen],'x',ms=4,label='NN occupied Ritz value')
                ax.set_xticks(x,[label(v) for v in chosen],rotation=60,fontsize=8)
                ax.set(ylabel='Single-particle energy (MeV)',title='Neutrons' if species=='n' else 'Protons')
                ax.grid(alpha=.2);ax.legend(fontsize=8)
            fig.suptitle(case);fig.tight_layout()
            fig.savefig(out/'single_particle_energies.png',dpi=160);fig.savefig(out/'single_particle_energies.pdf');plt.close(fig)
    write_csv(comparison/'single_particle_mae.csv',all_metrics)
    write_csv(comparison/'single_particle_levels_all.csv',all_levels)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,key,title in zip(axes,['h_level_mae_mev','canonical_level_mae_mev'],['NN H spectrum vs Fortran','Occupied-space Ritz spectrum vs Fortran']):
        for model in ['PKA1','PKO2']:
            data=[next(x for x in all_metrics if x['model']==model and x['nucleus']==n and x['species']=='all') for n in NUCLEI]
            ax.plot(NUCLEI,[x[key] for x in data],'o-',label=model)
        ax.set(title=title,ylabel='Occupied-level MAE (MeV)');ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(comparison/'single_particle_mae.png',dpi=180);fig.savefig(comparison/'single_particle_mae.pdf');plt.close(fig)
    (comparison/'single_particle_definitions.json').write_text(json.dumps(dict(
        scope='All occupied neutron/proton (species, kappa, radial principal n) levels; unoccupied/continuum states excluded.',
        mae='Unweighted mean absolute NN minus Core energy difference over distinct occupied orbitals; n/p/all separately. Degeneracy-weighted MAE is a separate column.',
        primary_spectrum='Full saved NN Hamiltonian eigenvalues selected by factor overlap, reproducing previous single_particle_levels.csv; postprocessing diagonalization, no training.',
        canonical_spectrum='Eigenvalues of Q^T H Q in occupied space; canonical spinors Q U are density-preserving rotations of equal-occupation trained factors. Not full-H eigenstates unless stationary.',
        spinors='Radial G,F, unit fm^(-1/2), not G/r and F/r. One common phase aligned to Core; no independent G/F sign choice.',
        reference='Four Sn132/Pb208 references hit 500 iterations without satisfying 1e-10 residual tolerance. Flags retained.',
        training='No updates during this postprocessing. Per-case NN status and Sigma thresholds are retained in summaries; mixed continuation stages are not a single common-threshold benchmark. Energy MAE is not the Sigma change convergence criterion.'),indent=2))
    print(json.dumps([x for x in all_metrics if x['species']=='all'],indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--reuse-plots',action='store_true',help='Reuse existing case plots only when their underlying case data are unchanged.')
    args=p.parse_args();make_plots(args.root,args.reuse_plots)
