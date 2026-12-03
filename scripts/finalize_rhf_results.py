"""Export stopped checkpoints and compare references, with zero NN updates."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--worker')
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()
    root, base = args.root.resolve(), args.base.resolve()
    record = json.loads((root/'stop_record.json').read_text())
    source = Path(record['source_root'])/'code'
    python = str(base/'.venv/bin/python')
    if args.worker:
        case = next(c for c in record['cases'] if c['name'] == args.worker)
        out = root/'outputs'/case['name']; out.mkdir(exist_ok=True)
        status = root/'logs'/(case['name']+'.status')
        env = dict(os.environ, PYTHONPATH=str(source), CUDA_VISIBLE_DEVICES=str(args.gpu),
                   OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
        start = time.perf_counter()
        try:
            status.write_text('EVALUATING_CHECKPOINT\n')
            subprocess.run([python, str(root/'evaluate_checkpoint.py'), case['checkpoint'],
                '--device', 'cuda', '--torch-threads', '2', '--stopped-by-user',
                '--out', str(out)], env=env, cwd=source, check=True)
            evaluation_seconds = time.perf_counter()-start
            summary = json.loads((out/'summary.json').read_text())
            nucleus=summary['nucleus']; model=summary['functional']
            status.write_text('COMPARING\n')
            work=out/'core_work';work.mkdir(exist_ok=True)
            command=[python,'-m','dpl_rhf','compare-core','--kind','rhf','--result',str(out),
                '--model',model,'--z',str(nucleus['z']),'--n',str(nucleus['n']),
                '--core-dir',str(base/'Core-1204'),'--out',str(out/'core')]
            env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
            subprocess.run(['bash','-c',
                'set +u; source /opt/intel-2020/bin/compilervars.sh intel64 >/dev/null || exit; exec "$@"',
                'bash',*command],cwd=work,env=env,check=True)
            (out/'postprocessing_timing.json').write_text(json.dumps(dict(
                checkpoint_evaluation_and_export_seconds=evaluation_seconds,
                postprocessing_total_seconds=time.perf_counter()-start,
                optimizer_steps=0),indent=2))
            subprocess.run([python,str(source/'scripts/plot_rhf_precision_run.py'),
                            '--run-dir',str(out)],cwd=source,env=env,check=True)
            status.write_text('STOPPED_RESULT_EXPORTED_AND_COMPARED\n')
        except BaseException:
            status.write_text('POSTPROCESSING_FAILED\n')
            raise
        return
    manifest=[]; gpu=0
    for case in record['cases']:
        if not case['stopped_by_user']:
            original=Path(case['original_output']);target=root/'outputs'/case['name']
            shutil.copytree(original,target,ignore=shutil.ignore_patterns(
                '*.pt','*.tmp','core_work','.training.lock'),dirs_exist_ok=False)
            manifest.append(dict(name=case['name'],action='copied_finished_result',source=str(original)))
            continue
        command=[python,str(Path(__file__).resolve()),'--root',str(root),'--base',str(base),
                 '--worker',case['name'],'--gpu',str(gpu)]
        with (root/'logs'/(case['name']+'.log')).open('w') as log:
            process=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,
                                     stderr=subprocess.STDOUT,start_new_session=True)
        manifest.append(dict(name=case['name'],action='evaluation_only',gpu=gpu,pid=process.pid))
        gpu+=1
    (root/'postprocessing_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2))


if __name__=='__main__':
    main()
