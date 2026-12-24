"""Unified Q5/Q10 Qlib runner; all groups have 10% volume capacity."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from prediction_panel import DATASETS, MODEL_SPECS, load_common_panel, _assign_groups, KEYS
from refreshed_inputs import prepare_quotes


def verify_frozen_inputs(root: Path) -> int:
    """Validate 18 split files, 30 predictions and the shared data loader."""
    manifest=json.loads(Path(__file__).with_name('frozen_inputs.json').read_text(encoding='utf-8'))
    paths=[]
    for old,expected in manifest['files'].items():
        if old.startswith('data/'):
            path=root/old
        elif old.endswith('/data.py'):
            path=root/'Chronos/Chronos_代码/Chronos_LatestData_A800/data.py'
        else:
            parts=Path(old).parts
            model=parts[1]
            filename=parts[-1]
            if model=='Chronos':model='Chronos-ZS' if 'ZS' in filename else 'Chronos-FT'
            folder,actual_name=MODEL_SPECS[model]
            assert filename==actual_name
            path=root/folder/parts[-2]/actual_name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError(f'Frozen input missing or changed: {path}')
        paths.append(path)
    return len(paths)


def main(fixed_groups: int | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parent.parent)
    parser.add_argument('--groups',type=int,choices=(5,10),required=fixed_groups is None)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--preflight-only',action='store_true')
    args=parser.parse_args()
    n=fixed_groups or args.groups
    root=args.project_root.expanduser().resolve()
    print('Frozen input SHA-256 verified:',verify_frozen_inputs(root),flush=True)
    panel,audit=load_common_panel(root)
    if not audit.min_cross_section.ge(100).all():raise ValueError('Too few assets in common panel')
    print(audit[['dataset','common_rows','signal_times','min_cross_section']].to_string(index=False),flush=True)
    if args.preflight_only:
        with TemporaryDirectory(prefix='qlib_preflight_') as temp:
            for dataset in DATASETS:
                data=panel.loc[panel.dataset.eq(dataset)]
                for model in MODEL_SPECS:
                    scores=data[KEYS+[f'score_{model}']].rename(columns={f'score_{model}':'score'})
                    groups=_assign_groups(scores,n)
                    if set(groups.group)!={*range(1,n+1)}:
                        raise ValueError(f'{dataset}/{model}: incomplete group assignments')
                schedule,calendar,quotes,codes=prepare_quotes(root,dataset,data,Path(temp)/dataset)
                if len(schedule)!=data.entry_time.nunique() or not codes or calendar.empty or quotes.empty:
                    raise ValueError(f'{dataset}: incomplete quote construction')
                print(f'PREFLIGHT {dataset}: {len(schedule)} schedules, {len(codes)} assets, Q{n} groups',flush=True)
        return
    out=(args.output or Path(__file__).resolve().parent/'outputs'/('五分组' if n==5 else '十分组')).expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Output not empty: {out}. Choose an empty output for the new common specification.')
    out.mkdir(parents=True,exist_ok=False) if not out.exists() else None
    from run_group_complete import run
    for dataset in DATASETS:
        print('RUN',dataset,'Q'+str(n),flush=True)
        run(root,out/'qlib_results'/dataset,n,datasets=[dataset],volume_cap=.1)
        # Matched top-group capacity sensitivity, same costs and baseline.
        run(root,out/'无容量约束对照'/dataset,n,datasets=[dataset],volume_cap=None,top_only=True)
    from analyze_group_results import analyze
    analyze(out/'qlib_results',out,n)
    print('COMPLETE',out,flush=True)


if __name__=='__main__':
    main()
