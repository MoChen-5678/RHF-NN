"""Launch isolated RHF jobs on the already configured remote machine.

The source tree is ROOT/code; no files outside ROOT are changed. Core-1204
and the existing Python environment are read from BASE.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

NUCLEI = {'O16': (8, 8), 'Ca40': (20, 20), 'Ca48': (20, 28),
          'Sn132': (50, 82), 'Pb208': (82, 126)}

def write(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def worker(args):
    root, base = args.root.resolve(), args.base.resolve()
    model = args.worker
    name = model + '_' + args.nucleus
    z, n = NUCLEI[args.nucleus]
    out = root / 'outputs' / name
    out.mkdir(parents=True, exist_ok=True)
    status = root / 'jobs' / (name + '.status')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu),
               OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
               PYTHONPATH=str(root / 'code'))
    python = str(base / '.venv/bin/python')
    command = [python, '-u', '-m', 'dpl_rhf', 'train-rhf',
               '--model', model, '--z', str(z), '--n', str(n), '--epochs', str(args.epochs),
               '--device', 'cuda', '--torch-threads', '2',
               '--converge-sigma-kev', str(args.sigma_threshold_kev), '--convergence-window', '10',
               '--convergence-patience', '20', '--sigma-lr-patience', '100',
               '--min-lr', '2e-5', '--print-every', '10', '--checkpoint-every', '25',
               '--out', str(out)]
    resumed = args.resume_if_present and (out / 'training_checkpoint.pt').is_file()
    if resumed:
        command.append('--resume')
    write(out / 'run_provenance.json', dict(command=command, gpu=args.gpu,
          source_manifest=str(root / 'source-manifest.json'),
          initialization='resume saved evaluated checkpoint' if resumed else 'original analytic seed; no trained checkpoint',
          resumed_checkpoint=resumed,
          nucleus=args.nucleus, z=z, n=n,
          baseline='hard-v4-a100-20261107T180743Z' if args.nucleus == 'O16' else None,
          convergence=f'max internal n/p Sigma+/- 10-epoch change < {args.sigma_threshold_kev:g} keV for 20 consecutive epochs'))
    start = time.perf_counter()
    timing = {}
    try:
        status.write_text('TRAINING\n')
        phase = time.perf_counter()
        result = subprocess.run(command, cwd=root / 'code', env=env)
        timing['training_process_seconds'] = time.perf_counter() - phase
        timing['training_exit_code'] = result.returncode
        write(out / 'timing.json', timing)
        if result.returncode:
            status.write_text('TRAIN_FAILED\n')
            return result.returncode
        status.write_text('COMPARING\n')
        work = out / 'core_work'
        work.mkdir(exist_ok=True)
        compare = [python, '-u', '-m', 'dpl_rhf', 'compare-core', '--kind', 'rhf',
                   '--result', str(out), '--model', model, '--z', str(z), '--n', str(n),
                   '--core-dir', str(base / 'Core-1204'), '--out', str(out / 'core')]
        env.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        phase = time.perf_counter()
        result = subprocess.run(['bash', '-c',
            'set +u; source /opt/intel-2020/bin/compilervars.sh intel64 >/dev/null || exit; exec "$@"',
            'bash', *compare], cwd=work, env=env)
        timing['fortran_phase_seconds'] = time.perf_counter() - phase
        timing['comparison_exit_code'] = result.returncode
        if result.returncode == 0:
            status.write_text('PLOTTING\n')
            write(out / 'timing.json', timing)
            phase = time.perf_counter()
            result = subprocess.run([python, str(root / 'code/scripts/plot_rhf_precision_run.py'),
                                     '--run-dir', str(out)], cwd=root / 'code', env=env)
            timing['training_plot_seconds'] = time.perf_counter() - phase
            timing['plot_exit_code'] = result.returncode
            status.write_text('FINISHED_WITH_COMPARISON\n' if result.returncode == 0 else 'PLOT_FAILED\n')
        else:
            status.write_text('COMPARE_FAILED\n')
        return result.returncode
    except BaseException:
        status.write_text('WRAPPER_FAILED\n')
        raise
    finally:
        timing['wrapper_total_seconds'] = time.perf_counter() - start
        timing['scope'] = ('training_process includes Python startup, backend/network initialization, training and exports; '
                           'process times cover this invocation only; cumulative resumed training wall is in summary.timing; '
                           'fortran_phase includes Core solving and comparison plots; core_solve_seconds is recorded separately')
        write(out / 'timing.json', timing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=10000)
    parser.add_argument('--worker', choices=['PKA1', 'PKO2'])
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--nucleus', choices=NUCLEI, default='O16')
    parser.add_argument('--nuclei', nargs='+', choices=NUCLEI, default=['O16'])
    parser.add_argument('--models', nargs='+', choices=['PKA1', 'PKO2'], default=['PKA1', 'PKO2'])
    parser.add_argument('--first-gpu', type=int, default=0)
    parser.add_argument('--sigma-threshold-kev', type=float, default=10.0)
    parser.add_argument('--resume-if-present', action='store_true')
    args = parser.parse_args()
    if args.worker:
        raise SystemExit(worker(args))
    root = args.root.resolve()
    for directory in ('outputs', 'jobs', 'logs'):
        (root / directory).mkdir(parents=True, exist_ok=True)
    if (root / 'jobs/manifest.json').exists():
        raise SystemExit('This experiment has already been launched; use a new root.')
    cases = [(model, nucleus) for nucleus in args.nuclei for model in args.models]
    if len(set(cases)) != len(cases) or not 0 <= args.first_gpu < 8 or args.first_gpu + len(cases) > 8:
        raise SystemExit('Each distinct case requires its own GPU, within GPU 0 through 7.')
    manifest = []
    for gpu, (model, nucleus) in enumerate(cases, start=args.first_gpu):
        name = model + '_' + nucleus
        command = [str(args.base.resolve() / '.venv/bin/python'), str(Path(__file__).resolve()),
                   '--root', str(root), '--base', str(args.base.resolve()),
                   '--epochs', str(args.epochs), '--worker', model, '--gpu', str(gpu),
                   '--nucleus', nucleus, '--sigma-threshold-kev', str(args.sigma_threshold_kev)]
        if args.resume_if_present:
            command.append('--resume-if-present')
        with (root / 'logs' / (name + '.log')).open('w') as log:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        (root / 'jobs' / (name + '.pid')).write_text(str(process.pid) + '\n')
        manifest.append(dict(model=model, nucleus=nucleus, gpu=gpu, pid=process.pid, command=command))
    write(root / 'jobs/manifest.json', manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
