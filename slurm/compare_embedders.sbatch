#!/bin/bash -l
#SBATCH --job-name=ft_embedders
#SBATCH --account=davidhelman
#SBATCH --output=/sci/labs/davidhelman/d_usenko/fruit_tracking/logs/%x_%j.out
# Offline fingerprint comparison (MARS / OSNet-AIN, author and fruit weights, vs frozen DINO). Arguments go to the script.
set -euo pipefail
N=/sci/nosnap/davidhelman/d_usenko/fruit_tracking; CODE=/sci/labs/davidhelman/d_usenko/fruit_tracking/code
LOG=/sci/labs/davidhelman/d_usenko/fruit_tracking/logs/throughput; mkdir -p $LOG
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} PYTHONUNBUFFERED=1 TORCH_HOME=$N/torch_hub HF_HOME=/sci/labs/davidhelman/d_usenko/fruit_tracking/hf_home
PY=$N/venv_tracking/bin/python; cd $CODE
GPU=$($PY -c "import torch; print(torch.cuda.get_device_name(0))" 2>/dev/null || true)
start=$(date +%s)
set +e; PYTHONPATH=$CODE $PY scripts/compare_embedders.py "$@"; status=$?; set -e
echo "{\"job\":\"$SLURM_JOB_ID\",\"step\":\"compare_embedders\",\"host\":\"$(hostname)\",\"gpu\":\"$GPU\",\"seconds\":$(( $(date +%s) - start )),\"exit\":$status,\"end\":\"$(date -Is)\"}" >> $LOG/training.jsonl
exit $status
