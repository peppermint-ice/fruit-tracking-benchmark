#!/usr/bin/env bash
# Copy everything this repository wrote (runs, training, evaluation) to Google Drive.
# Uses the rclone remote from config/paths.yaml (scope drive.file). Copies only; never deletes on Drive.
set -euo pipefail
cd "$(dirname "$0")/.."
read -r WORK REMOTE < <(python3 -c "
import sys; sys.path.insert(0, '.')
from fruit_tracking.config import paths
p = paths(); print(p['work'], p['drive_remote'])")
rclone copy "$WORK" "$REMOTE" --exclude "cache/**" --transfers 4 --checkers 8 --progress
