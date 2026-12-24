#!/bin/bash -l
#SBATCH --job-name=ft_step0
#SBATCH --account=davidhelman
#SBATCH --partition=glacier
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --array=0-11
#SBATCH --output=/sci/labs/davidhelman/d_usenko/fruit_tracking/logs/step0_%A_%a.out
# Step 0 on Moriah: 1,107 takes split into 12 array tasks; one JSON line per take in logs/throughput/.
set -euo pipefail
N=/sci/nosnap/davidhelman/d_usenko/fruit_tracking; CODE=/sci/labs/davidhelman/d_usenko/fruit_tracking/code
LOG=/sci/labs/davidhelman/d_usenko/fruit_tracking/logs/throughput; mkdir -p $LOG
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=$N/venv_tracking/bin/python; cd $CODE
echo "{\"job\":\"$SLURM_JOB_ID\",\"task\":$SLURM_ARRAY_TASK_ID,\"host\":\"$(hostname)\",\"cpu\":\"$(lscpu | sed -n 's/^Model name: *//p')\",\"start\":\"$(date -Is)\"}" >> $LOG/step0_tasks.jsonl
$PY scripts/00_prepare_inputs.py --source yolo --rule by_plant --output $N/take_inputs_by_plant \
    --part $SLURM_ARRAY_TASK_ID --parts 12 --log $LOG/step0_takes_$SLURM_ARRAY_TASK_ID.jsonl
if [ "$SLURM_ARRAY_TASK_ID" = 0 ]; then   # cross-machine check: original rule, compared on the laptop with the earlier inputs
  $PY scripts/00_prepare_inputs.py --source yolo --rule red --output $N/validation_red \
      --takes p002_r01_t02 p021_r03_t03 p029_r01_t02 p035_r02_part2_t10 p035_r03_t09
fi
echo "{\"job\":\"$SLURM_JOB_ID\",\"task\":$SLURM_ARRAY_TASK_ID,\"end\":\"$(date -Is)\"}" >> $LOG/step0_tasks.jsonl
