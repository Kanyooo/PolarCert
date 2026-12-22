# PolarCert

Use Python 3.12 from the repository root. Rebuild all paper tables offline from the recorded data in a new directory under `runs/`:

    python reproduce.py verify

Recompute CPU experiments and run the tests:

    python -m pip install -r requirements-cpu.txt
    python reproduce.py cpu
    python reproduce.py finite
    python reproduce.py timing

For a new RTX 4090 run, use Linux, NumPy and CUDA-enabled PyTorch 2.8.0:

    python reproduce.py prepare-gpu
    cd runs/gpu
    bash run.sh 0 1
    python compare.py

For three nodes, prepare a copy on each and run `bash run.sh R 3` with R = 0, 1, 2. In a fresh prepared directory, run `python merge.py DIR0 DIR1 DIR2` with the three work/full directories, then `python report.py work/full` and `python compare.py`.
