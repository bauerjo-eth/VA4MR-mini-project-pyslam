#!/bin/sh
# Several runs at once: "sh depth_slam/batch.sh 8 < jobs.txt", one line of run.py arguments per job.
cd "$(dirname "$0")/.." && mkdir -p depth_slam/logs
export PYTHONPATH=. OMP_NUM_THREADS=1 PY=${PYTHON:-python}
nice -n 10 xargs -P "${1:-4}" -I{} sh -c '$PY depth_slam/run.py {} 2> "depth_slam/logs/$(echo {} | tr -d "-" | tr " /" "__").txt" > /dev/null'
