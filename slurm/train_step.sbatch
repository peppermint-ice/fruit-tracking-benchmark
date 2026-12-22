#!/bin/bash -l
#SBATCH --job-name=ft_train
#SBATCH --account=davidhelman
#SBATCH --output=/sci/labs/davidhelman/d_usenko/fruit_tracking/logs/train_%x_%j.out
# Fruit training of MARS, OSNet-AIN and AFLink: argument 1 is "dataset" (CPU) or "train" (GPU).
# Partition, resources and dependencies are given on the sbatch command line.
set -euo pipefail
N=/sci/nosnap/davidhelman/d_usenko/fruit_tracking; CODE=/sci/labs/davidhelman/d_usenko/fruit_tracking/code
LOG=/sci/labs/davidhelman/d_usenko/fruit_tracking/logs/throughput; mkdir -p $LOG
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} PYTHONUNBUFFERED=1
PY=$N/venv_tracking/bin/python; cd $CODE
GPU=$($PY -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')" 2>/dev/null || true)
start=$(date +%s)
set +e; PYTHONPATH=$CODE $PY scripts/03_train.py $1 --device ${2:-cuda}; status=$?; set -e
echo "{\"job\":\"$SLURM_JOB_ID\",\"step\":\"$1\",\"host\":\"$(hostname)\",\"gpu\":\"$GPU\",\"cpus\":${SLURM_CPUS_PER_TASK:-1},\"seconds\":$(( $(date +%s) - start )),\"exit\":$status,\"end\":\"$(date -Is)\"}" >> $LOG/training.jsonl
exit $status
