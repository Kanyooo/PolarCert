"""One isolated working copy per run."""
import os,sys,shutil,tempfile,hashlib,subprocess,argparse
from pathlib import Path
if not __debug__ or sys.version_info<(3,10): raise SystemExit('Use Python 3.10+ with assertions enabled.')
home=Path(__file__).resolve().parent
ap=argparse.ArgumentParser()
ap.add_argument('task',choices=['tables','demo','verify','finite','timing'])
args=ap.parse_args()
base=home/'runs';base.mkdir(exist_ok=True)
root=Path(tempfile.mkdtemp(prefix=args.task+'-',dir=base))
print('Output:',root,flush=True)
for name in ['sources','records','tables','checks']:shutil.copytree(home/name,root/name)
os.chdir(root)
for var in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','RAYON_NUM_THREADS'):os.environ[var]='1'
def py(*cmd,cwd=root):
    print('Running',*cmd,flush=True)
    subprocess.run([sys.executable,'-B',*cmd],cwd=cwd,check=True)
cpu='sources/cpu/'
j=root/cpu/'jkn'

if args.task=='demo':
    py('-c',"""import core as c
z=c.generate(8,'PS3-64','uniform16')
for k in c.METHODS:
    r=c.compute(z,k)
    print(k,r['lower'],r['upper'],r['gap'])
    assert r['passed']
""",cwd=j)
if args.task=='finite':
    for s in ['sources/grid/configs/config_sweep.py',cpu+'paired_bounds.py',cpu+'baselines/compare.py',cpu+'solver/verify_gap.py',cpu+'solver/refine.py',cpu+'modern/qc.py']:
        py(s)
    py(cpu+'modern/qc.py','--separate')
    py(cpu+'modern/output_sdp.py')
if args.task in ('finite','verify'):
    for s in [cpu+'check_exact.py',cpu+'modern/audit.py','checks/recheck_grid.py']:py(s)
if args.task=='timing':
    if (j/'raw').exists(): (j/'raw').rename(j/'reference_raw')
    for s in ['prepare.py','run.py','extra.py']:py(s,cwd=j)
    py('worker.py','512','mw','1e-6','3',cwd=j)
    for s in ['inclusive.py','summarize.py']:py(s,cwd=j)
if args.task=='tables':py('summarize.py',cwd=j)
py('checks/summarize.py')
py('checks/appendices.py')
print('Tables:',root/'tables')
