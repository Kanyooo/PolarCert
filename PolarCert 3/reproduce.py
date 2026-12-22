"""Run an experiment or rebuild tables from the recorded observations."""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from tools.tables import table_set

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
EX = ROOT / 'experiments'


def run(cwd, *args):
    subprocess.run([sys.executable, '-B', *args], cwd=cwd, check=True)


def shared_files(dest):
    for name in ('coefficients.py', 'UPSTREAM_LICENSE.txt'):
        shutil.copyfile(ROOT / 'polarcert' / name, dest / name)


def prepare_cpu(base):
    bench = base / 'benchmarks'
    shutil.copytree(EX / 'benchmarks', bench)
    shared_files(bench / 'sources/polynomials')
    (bench / 'records').mkdir()
    (bench / 'tables').mkdir()
    cpu = bench / 'sources/cpu'
    jkn = cpu / 'jkn'
    paths = [
        bench / 'records/output_check.csv', bench / 'records/stepwise_check.csv',
        bench / 'sources/grid/configs/config_bounds.csv', cpu / 'paired_bounds.csv',
        cpu / 'baselines/bounds.csv', cpu / 'solver/boundary_cases.csv',
        jkn / 'inclusive.csv',
        *(cpu / 'modern' / (s + '.csv') for s in ('qc','separate_qc','verified','output_sdp')),
    ]
    for path in paths:
        with gzip.open(DATA / (path.name + '.gz'), 'rb') as f:
            path.write_bytes(f.read())

    # Each solver/size group contains one memory measurement and 24 timing trials.
    raw = jkn / 'raw'
    raw.mkdir()
    with gzip.open(DATA / 'solvers.json.gz', 'rt') as f:
        records = json.load(f)
    assert len(records) == 39
    for group in records:
        meta, trials = group['profile'], group['runs']
        assert meta['method'] in ('exchange','socp','original','blocks','mw')
        stem = f"{meta['method']}_{int(meta['n'])}_1e-06"
        (raw / (stem+'.json')).write_text(json.dumps(meta))
        with (raw / (stem+'.csv')).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(trials[0]))
            w.writeheader()
            w.writerows(trials)
    run(jkn, 'summarize.py')
    return bench


def rebuild(out, fresh):
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        bench = prepare_cpu(base)
        run(bench, 'checks/summarize.py')
        run(bench, 'checks/appendices.py')
        band = base / 'interval'
        shutil.copytree(EX / 'interval', band)
        shared_files(band)
        shutil.copyfile(ROOT/'polarcert/original.json', band/'lower/original.json')
        if fresh:
            for task in ('run', 'crosscheck', 'sweep'):
                run(band, task + '.py')
            shutil.copytree(band, out/'interval-run')
        else:
            for name in ('comparison.csv', 'crosscheck.csv', 'sweep.csv'):
                shutil.copyfile(DATA/name, band/name)
        run(band, 'check.py')
        table_set(out/'tables', bench, band, DATA/'gpu.json.gz')


def main():
    if not __debug__:
        sys.exit('Enable assertions.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', nargs='?', default='verify', choices=[
        'verify','cpu','interval','finite','timing','demo','prepare-gpu'])
    task = parser.parse_args().task
    for line in (ROOT/'SHA256SUMS').read_text().splitlines():
        sha, name = line.split('  ',1)
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != sha:
            sys.exit('Reference data changed: ' + name)
    for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS',
                'VECLIB_MAXIMUM_THREADS','RAYON_NUM_THREADS'):
        os.environ[key] = '1'
    base = ROOT/'runs'
    base.mkdir(exist_ok=True)
    if task == 'prepare-gpu':
        dest = base/'gpu'
        if dest.exists():
            sys.exit('runs/gpu already exists. Reuse it to resume or move it before preparing a new run.')
        shutil.copytree(EX/'gpu4090', dest)
        shared_files(dest)
        print('GPU run directory:', dest)
        return
    out = Path(tempfile.mkdtemp(prefix=task+'-',dir=base))
    if task in ('verify','interval','cpu'):
        rebuild(out,task != 'verify')
    if task in ('cpu','finite','timing','demo'):
        bench = prepare_cpu(out)
        run(bench, 'run.py', 'verify' if task=='cpu' else task)
        if task=='cpu':
            run(ROOT,'-m','unittest','discover','-s','tests','-v')
    print('PASS', task, out)


if __name__ == '__main__':
    main()
