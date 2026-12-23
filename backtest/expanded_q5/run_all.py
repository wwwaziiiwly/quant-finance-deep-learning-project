"""Reproduce the six expanded-data Qlib quintile experiments at the frozen commit."""
from pathlib import Path
import argparse
import hashlib
import json
import concurrent.futures
import os
import subprocess
import sys
from refreshed_inputs import DATASETS

COMMIT='cf59472ef964c37cd6e6c6d3f944b3a3d9f2fd98'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root',type=Path,required=True)
    p.add_argument('--output',type=Path)
    p.add_argument('--check-inputs-only',action='store_true')
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    root=args.project_root.expanduser().resolve()
    manifest=json.loads((Path(__file__).resolve().parent/'frozen_inputs.json').read_text())
    for relative,expected in manifest['files'].items():
        file=root/relative
        if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest()!=expected:
            raise ValueError('Frozen source input differs or is missing: '+relative)
    print('Verified '+str(len(manifest['files']))+' frozen inputs from '+manifest['source_commit'],flush=True)
    if args.check_inputs_only:return
    if args.output is None:p.error('--output is required unless --check-inputs-only is used')
    out=args.output.expanduser().resolve()
    if out.exists() and any(out.iterdir()):raise FileExistsError('Use an empty output directory to preserve prior results')
    out.mkdir(parents=True,exist_ok=True);code=Path(__file__).resolve().parent
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLBACKEND='Agg',MLFLOW_DISABLE_AGENT_HINT='1')
    def one(dataset):
        with (out/(dataset+'.log')).open('w') as log:
            subprocess.run([sys.executable,'-B',str(code/'run_q5_complete.py'),'--project-root',str(root),
                '--output',str(out/'results'/dataset),'--datasets',dataset,'--volume-cap','0.1'],
                env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        print(dataset+' completed',flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1,min(args.workers,6))) as pool:
        for f in concurrent.futures.as_completed([pool.submit(one,d) for d in DATASETS]):f.result()
    subprocess.run([sys.executable,'-B',str(code/'analyze_expanded.py'),'--results',str(out/'results'),
        '--output',str(out/'report')],env=env,check=True)
    print('All 228 accounts and the statistical report completed. XLSX is the separately verified delivery snapshot.')


if __name__=='__main__':main()
