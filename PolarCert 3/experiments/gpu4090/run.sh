#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py="${PYTHON:-python3}"
if [ "$1" = cpu ];then exec "$py" -u launch.py cpu 0 1;fi
"$py" -u launch.py smoke "$1" "$2"
exec "$py" -u launch.py full "$1" "$2"
