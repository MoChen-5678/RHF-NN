"""Run explicit sequential case lanes, with one training job per GPU."""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import time

from run_remote_rhf_precision import NUCLEI, write

def case(value, default_model):
    model, nucleus = value.split('/', 1) if '/' in value else (default_model, value)
    if model not in {'PKA1', 'PKO2'} or nucleus not in NUCLEI:
        raise ValueError('case must be a nucleus or MODEL/nucleus')
    return model, nucleus

def parse_lane(value):
    gpu, names = value.split(':', 1)
    gpu, names = int(gpu), names.split(',')
    if gpu not in range(8) or not names or any(name.split('/')[-1] not in NUCLEI for name in names):
        raise ValueError('lane must be GPU:nucleus,nucleus with GPU in 0..7')
    return gpu, names


def run_lane(args):
    root, base = args.root.resolve(), args.base.resolve()
    gpu, names = parse_lane(args.lane[0])
    with (root / 'jobs' / f'lane_{gpu}.lock').open('w') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        records = []
        for item in names:
            model, nucleus = case(item, args.model)
            name = model + '_' + nucleus
            status = root / 'jobs' / (name + '.status')
            status.write_text('WAITING_GPU\n')
            while True:
                raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used',
                                               '--format=csv,noheader,nounits'], text=True)
                usage = {int(row.split(',')[0]): int(row.split(',')[1])
                         for row in raw.strip().splitlines()}
                if usage[gpu] < 100:
                    break
                time.sleep(15)
            command = [str(base / '.venv/bin/python'),
                       str(root / 'code/scripts/run_remote_rhf_precision.py'),
                       '--root', str(root), '--base', str(base), '--worker', model,
                       '--nucleus', nucleus, '--gpu', str(gpu), '--epochs', str(args.epochs),
                       '--sigma-threshold-kev', str(args.sigma_threshold_kev)]
            if args.resume_if_present:
                command.append('--resume-if-present')
            with (root / 'logs' / (name + '.log')).open('w') as log:
                process = subprocess.Popen(command, stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True)
                (root / 'jobs' / (name + '.pid')).write_text(str(process.pid) + '\n')
                record = dict(nucleus=nucleus, model=model, gpu=gpu, pid=process.pid,
                              command=command, exit_code=None)
                records.append(record)
                write(root / 'jobs' / f'lane_{gpu}.json', records)
                record['exit_code'] = process.wait()
                if record['exit_code'] and status.read_text().strip() in {'WAITING_GPU', 'TRAINING', 'COMPARING', 'PLOTTING'}:
                    status.write_text('WORKER_EXITED_WITH_ERROR\n')
                write(root / 'jobs' / f'lane_{gpu}.json', records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--model', choices=['PKA1', 'PKO2'], required=True)
    parser.add_argument('--lane', action='append', required=True)
    parser.add_argument('--epochs', type=int, default=10000)
    parser.add_argument('--worker-lane', action='store_true')
    parser.add_argument('--sigma-threshold-kev', type=float, default=10.0)
    parser.add_argument('--resume-if-present', action='store_true')
    args = parser.parse_args()
    lanes = [parse_lane(value) for value in args.lane]
    if args.epochs < 1 or len({gpu for gpu, _ in lanes}) != len(lanes):
        parser.error('positive epoch cap and unique GPU lanes required')
    names = [case(n, args.model) for _, nuclei in lanes for n in nuclei]
    if len(set(names)) != len(names):
        parser.error('a nucleus may appear only once in this queue')
    if args.worker_lane:
        if len(lanes) != 1:
            parser.error('worker takes exactly one lane')
        run_lane(args)
        return
    root = args.root.resolve()
    for directory in ('jobs', 'logs', 'outputs'):
        (root / directory).mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents a second queue from duplicating these cases.
    with (root / 'jobs/queue-manifest.json').open('x') as handle:
        json.dump({'launching': True}, handle)
    records = []
    for value, (gpu, nuclei) in zip(args.lane, lanes):
        for item in nuclei:
            model, nucleus = case(item, args.model)
            (root / 'jobs' / (model + '_' + nucleus + '.status')).write_text('QUEUED\n')
        command = [str(args.base.resolve() / '.venv/bin/python'), str(Path(__file__).resolve()),
                   '--root', str(root), '--base', str(args.base.resolve()), '--model', args.model,
                   '--lane', value, '--epochs', str(args.epochs), '--worker-lane',
                   '--sigma-threshold-kev', str(args.sigma_threshold_kev)]
        if args.resume_if_present:
            command.append('--resume-if-present')
        with (root / 'logs' / f'lane_{gpu}.log').open('w') as log:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        records.append(dict(default_model=args.model, gpu=gpu, cases=[case(n, args.model) for n in nuclei], queue_pid=process.pid,
                            command=command))
    write(root / 'jobs/queue-manifest.json', records)
    print(json.dumps(records, indent=2))


if __name__ == '__main__':
    main()
