"""Current five-model quintile entry; original experiments remain in Git history."""
from pathlib import Path
import argparse
import subprocess
import sys

def main():
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root',type=Path,default=root)
    parser.add_argument('--output',type=Path,default=root/'backtest/outputs/五分组_扩容_新运行')
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--check-inputs-only',action='store_true')
    args=parser.parse_args()
    command=[sys.executable,'-B',str(Path(__file__).resolve().parent/'expanded_q5/run_all.py'),
             '--project-root',str(args.project_root),'--output',str(args.output),'--workers',str(args.workers)]
    if args.check_inputs_only:command.append('--check-inputs-only')
    subprocess.run(command,check=True)

if __name__=='__main__':main()
