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
GPU=$($PY -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')" 2>/dev/null || true)
start=$(date +%s); cd $CODE
stage=0
if [ "${STAGE_FRAMES:-0}" = 1 ]; then     # copy this job's frames from nosnap to the node's local disk first
  LOCAL=${TMPDIR:-/tmp}/ft_frames_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}; mkdir -p $LOCAL
  PYTHONPATH=$CODE $N/venv_tracking/bin/python scripts/list_images.py $FILE > $LOCAL.list
  (cd $LOCAL && xargs -a $LOCAL.list -n1 dirname | sort -u | xargs mkdir -p)          # folders first: parallel cp --parents races
  (cd $N/frames && xargs -a $LOCAL.list -P 8 -I{} cp {} $LOCAL/{})
  [ "$(find $LOCAL -name '*.png' | wc -l)" = "$(wc -l < $LOCAL.list)" ] || { echo "frame staging incomplete"; exit 3; }
  export FT_IMAGE_PREFIX_TO=$LOCAL; stage=$(( $(date +%s) - start ))
  trap "rm -rf $LOCAL $LOCAL.list" EXIT
fi
set +e; PYTHONPATH=$CODE $PY -m fruit_tracking.runner --job $FILE; status=$?; set -e
echo "{\"job\":\"$SLURM_JOB_ID\",\"task\":$SLURM_ARRAY_TASK_ID,\"file\":\"$(basename $FILE)\",\"method\":\"$METHOD\",\"host\":\"$(hostname)\",\"gpu\":\"$GPU\",\"cpus\":${SLURM_CPUS_PER_TASK:-1},\"seconds\":$(( $(date +%s) - start )),\"staging_seconds\":$stage,\"exit\":$status,\"end\":\"$(date -Is)\"}" >> $LOG/runs_$(basename $QUEUE).jsonl
exit $status
