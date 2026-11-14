#!/usr/bin/env bash
# Pull the newest code from GitHub and restart (run as root on the server):  bash /opt/visionsentinel/deploy/vultr/update.sh
set -euo pipefail
cd /opt/visionsentinel
git config --global --add safe.directory /opt/visionsentinel
git pull --ff-only
if [ "${CPU:-0}" != 1 ] && nvidia-smi >/dev/null 2>&1; then
  .venv/bin/pip install -q -r requirements.txt -r requirements-gpu.txt
else
  .venv/bin/pip install -q -r requirements.txt  # a CPU server: no PyTorch
fi
if [ -f requirements-cloud.txt ]; then .venv/bin/pip install -q -r requirements-cloud.txt; fi
cp deploy/vultr/visionsentinel.service /etc/systemd/system/visionsentinel.service
systemctl daemon-reload
chown -R vs:vs /opt/visionsentinel
systemctl restart visionsentinel
echo "Updated to $(git log --oneline -1). Logs: journalctl -u visionsentinel -f"
