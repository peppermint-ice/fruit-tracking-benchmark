#!/bin/bash -l
#SBATCH --job-name=ft_runs
#SBATCH --account=davidhelman
#SBATCH --output=/sci/labs/davidhelman/d_usenko/fruit_tracking/logs/runs_%A_%a.out
# Run job file number $SLURM_ARRAY_TASK_ID of a queue folder (argument 1). Partition, CPUs, memory, GPU and array
# range are given on the sbatch command line. One JSON line per job in logs/throughput/runs_<queue>.jsonl;
# per-take seconds are inside every result file.
set -euo pipefail
QUEUE=$1
N=/sci/nosnap/davidhelman/d_usenko/fruit_tracking; CODE=/sci/labs/davidhelman/d_usenko/fruit_tracking/code
LOG=/sci/labs/davidhelman/d_usenko/fruit_tracking/logs/throughput; mkdir -p $LOG
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MPLBACKEND=Agg
FILE=$(ls $QUEUE/*.json | sort | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
METHOD=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['method'])" $FILE)
PY=$N/venv_tracking/bin/python; [ "$METHOD" = ultrack ] && PY=$N/venv_ultrack/bin/python
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)
start=$(date +%s); cd $CODE
set +e; PYTHONPATH=$CODE $PY -m fruit_tracking.runner --job $FILE; status=$?; set -e
echo "{\"job\":\"$SLURM_JOB_ID\",\"task\":$SLURM_ARRAY_TASK_ID,\"file\":\"$(basename $FILE)\",\"method\":\"$METHOD\",\"host\":\"$(hostname)\",\"gpu\":\"$GPU\",\"cpus\":${SLURM_CPUS_PER_TASK:-1},\"seconds\":$(( $(date +%s) - start )),\"exit\":$status,\"end\":\"$(date -Is)\"}" >> $LOG/runs_$(basename $QUEUE).jsonl
exit $status
