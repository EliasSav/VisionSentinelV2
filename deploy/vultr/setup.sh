#!/usr/bin/env bash
# VisionSentinel on a Vultr server (Ubuntu 22.04 / 24.04). Run as root, from the clone:
#
#   bash /opt/visionsentinel/deploy/vultr/setup.sh
#
# It finds the kind of server by itself:
#   - Cloud GPU (a working NVIDIA driver): CUDA PyTorch + the YOLO26 .pt models, Ollama + Qwen3-VL as the AI check on
#     the server, Gemini as the second opinion when GEMINI_API_KEY is set;
#   - CPU only (Shared / Dedicated CPU plans, or CPU=1): the YOLO26 ONNX models on the processor and Gemini as the only
#     AI check (it needs GEMINI_API_KEY). No PyTorch, no Ollama: Qwen3-VL on a processor takes minutes per incident.
# Both: the dashboard as a service, Caddy for HTTPS at https://<ip-with-dashes>.sslip.io (or VS_DOMAIN from .env).
# It asks for the keys it needs (typed hidden in this terminal) and keeps them in .env, which never goes into git.
# Safe to run again: it skips what is already done. Another local AI model: QWEN_MODEL=qwen3-vl:8b-instruct.
set -euo pipefail
APP=/opt/visionsentinel
QWEN_MODEL="${QWEN_MODEL:-qwen3-vl:4b-instruct}"
say() { printf '\n\033[1;36m== %s\033[0m\n' "$*"; }
env_get() { grep -E "^$1=" .env 2>/dev/null | tail -1 | cut -d= -f2- | tr -d '\r' | sed -e 's/^"//' -e 's/"$//' || true; }
# KEY=value into .env, written by Python (keys and database URLs contain / & ? @ characters that break sed);
# the value travels in the environment, not on the command line
env_set() {
  VS_SET_VALUE="$2" python3 - "$1" <<'PY'
import os, pathlib, sys
key, val = sys.argv[1], os.environ["VS_SET_VALUE"]
p = pathlib.Path(".env")
lines = p.read_text(encoding="utf-8").splitlines() if p.exists() else []
for i, line in enumerate(lines):
    if line.startswith(key + "="):
        lines[i] = f"{key}={val}"
        break
else:
    lines.append(f"{key}={val}")
p.write_text("\n".join(lines) + "\n", encoding="utf-8")
PY
}
# a secret typed by you, only when .env has none yet and someone is at the keyboard
ask_secret() {
  local key=$1 question=$2 value
  if [ -n "$(env_get "$key")" ]; then echo "$key: already set in .env"; return 0; fi
  if [ ! -t 0 ]; then echo "$key: empty (set it with: nano $APP/.env)"; return 0; fi
  printf '\n%s\n  hidden: nothing appears while you paste or type. Enter alone = skip: ' "$question"
  IFS= read -rs value || true
  echo
  value=$(printf '%s' "$value" | tr -d '\r' | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')
  if [ -n "$value" ]; then env_set "$key" "$value"; echo "  saved in .env"; else echo "  skipped"; fi
}

cd "$(dirname "$(readlink -f "$0")")/../.."
if [ "$(pwd)" != "$APP" ]; then echo "The project must be in $APP (git clone ... $APP), not $(pwd)"; exit 1; fi
if [ "$(id -u)" != 0 ]; then echo "Run it as root (sudo bash $0)"; exit 1; fi

say "1/8 Hardware"
if [ "${CPU:-0}" != 1 ] && nvidia-smi >/dev/null 2>&1; then
  GPU=1
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  CUDA_DRIVER=$(nvidia-smi | grep -o 'CUDA Version: [0-9.]*' | grep -o '[0-9.]*$' || echo 0)
  echo "The driver supports CUDA $CUDA_DRIVER: the GPU setup (Qwen3-VL on this server)"
else
  if [ "${CPU:-0}" != 1 ] && lspci 2>/dev/null | grep -qi nvidia; then
    echo "This server has an NVIDIA card, but its driver does not work (nvidia-smi fails)."
    echo "Use a Vultr image with the NVIDIA driver, or run it as CPU=1 bash $0 to ignore the card."
    exit 1
  fi
  GPU=0
  echo "No graphics card: the CPU setup. $(nproc) processor cores, $(free -g | awk '/^Mem:/{print $2}') GB of memory."
  echo "Detection: YOLO26 ONNX on the processor. AI check: Gemini (Google) only."
fi

say "2/8 System packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -q
apt-get install -y -q python3-venv python3-pip python3-dev ffmpeg git curl ufw gnupg fonts-dejavu-core \
  debian-keyring debian-archive-keyring apt-transport-https libgl1 libglib2.0-0

say "3/8 Python environment (a few minutes)"
[ -x .venv/bin/python ] || python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
if [ "$GPU" = 1 ]; then
  # the newest PyTorch CUDA build this driver can run
  ver() { echo "$1" | awk -F. '{printf "%d%02d", $1, $2}'; }
  if   [ "$(ver "$CUDA_DRIVER")" -ge 1208 ]; then CU=cu128
  elif [ "$(ver "$CUDA_DRIVER")" -ge 1206 ]; then CU=cu126
  elif [ "$(ver "$CUDA_DRIVER")" -ge 1201 ]; then CU=cu121
  else CU=cu118; fi
  echo "PyTorch build: $CU"
  .venv/bin/pip install -q torch torchvision --index-url "https://download.pytorch.org/whl/$CU"
  .venv/bin/pip install -q -r requirements.txt -r requirements-gpu.txt
else
  .venv/bin/pip install -q -r requirements.txt  # ONNX Runtime, OpenCV, ...: no PyTorch on a CPU server
fi
if [ -f requirements-cloud.txt ]; then .venv/bin/pip install -q -r requirements-cloud.txt; fi
if [ "$GPU" = 1 ]; then
  .venv/bin/python -c "import torch; assert torch.cuda.is_available(), 'PyTorch does not see the GPU'; print('PyTorch sees', torch.cuda.get_device_name(0))"
else
  .venv/bin/python -c "import onnxruntime as o; print('ONNX Runtime', o.__version__, 'on', ', '.join(o.get_available_providers()))"
fi

say "4/8 YOLO26 models"
if [ "$GPU" = 1 ]; then .venv/bin/python scripts/download_models.py; else .venv/bin/python scripts/download_models.py --cpu; fi

say "5/8 The AI check"
if [ "$GPU" = 1 ]; then
  echo "Ollama + $QWEN_MODEL (it listens on this server only)"
  command -v ollama >/dev/null || curl -fsSL https://ollama.com/install.sh | sh
  systemctl enable --now ollama
  for _ in $(seq 60); do curl -sf http://127.0.0.1:11434/api/tags >/dev/null && break; sleep 1; done
  ollama pull "$QWEN_MODEL"
else
  echo "No local AI model on a CPU server: Gemini checks every confirmed incident (GEMINI_API_KEY, next step)."
fi

say "6/8 Settings (.env), keys and the service user"
[ -f .env ] || cp .env.example .env
# a .env (or a code copy) made on Windows has CRLF line ends: every value would end in an invisible \r
# (keys look "already set", the HTTPS address breaks Caddy). Plain LF, as Linux expects.
sed -i 's/\r$//' .env
chmod 600 .env
if [ "$GPU" = 0 ]; then
  # CPU defaults, unless .env already names something else (the GPU defaults of .env.example are replaced).
  # yolo26n keeps up with the video on 2-4 cores (~65 ms a frame on 2 cores); yolo26s needs ~8 cores for 10 fps.
  if [ "$(nproc)" -ge 8 ]; then CPU_MODEL=models/yolo26s.onnx; else CPU_MODEL=models/yolo26n.onnx; fi
  case "$(env_get VS_MODEL)" in ""|*.pt) env_set VS_MODEL "$CPU_MODEL";; esac
  case "$(env_get VS_IMGSZ)" in ""|960|1280) env_set VS_IMGSZ 640;; esac
  [ -n "$(env_get VS_FPS)" ] || env_set VS_FPS 10
  case "$(env_get VS_AI)" in ""|auto) env_set VS_AI gemini;; esac
  case "$(env_get VS_HOST_LABEL)" in ""|"a Vultr cloud GPU") env_set VS_HOST_LABEL "a Vultr cloud server (CPU)";; esac
  echo "Detector: $(env_get VS_MODEL) at $(env_get VS_FPS) frames/s, AI check: $(env_get VS_AI)"
fi
if [ "$GPU" = 1 ]; then
  ask_secret GEMINI_API_KEY "Gemini API key (aistudio.google.com -> Get API key). Optional: the second opinion."
else
  ask_secret GEMINI_API_KEY "Gemini API key (aistudio.google.com -> Get API key). NEEDED here: it is the only AI check."
fi
ask_secret TIGER_DATABASE_URL "Tiger Data service URL (postgres://...). Optional: the traffic and incident history."
ask_secret VS_OPERATOR_PASSWORD "An operator password you choose: only with it can someone press Start or edit the zones."
id -u vs >/dev/null 2>&1 || useradd --system --home-dir "$APP" --shell /usr/sbin/nologin vs
mkdir -p data/videos runs incidents outbox community
chown -R vs:vs "$APP"
git config --global --add safe.directory "$APP"
if [ "${RUN_TESTS:-1}" = 1 ]; then
  sudo -u vs .venv/bin/python -m pytest -q -p no:cacheprovider tests || echo "!! some tests failed (see above)"
fi

say "7/8 HTTPS address (Caddy)"
DOMAIN=$(env_get VS_DOMAIN | tr -d "' ")
if [ -z "$DOMAIN" ]; then
  IP=$(hostname -I | awk '{print $1}')
  DOMAIN="${IP//./-}.sslip.io"
fi
if ! command -v caddy >/dev/null; then
  curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' | gpg --dearmor --yes -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
  curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' > /etc/apt/sources.list.d/caddy-stable.list
  apt-get update -q && apt-get install -y -q caddy
fi
# the volunteers' pushes link to this address
[ -n "$(env_get VS_PUBLIC_URL)" ] || env_set VS_PUBLIC_URL "https://${DOMAIN%%,*}"
chown vs:vs .env
systemctl enable caddy >/dev/null 2>&1 || true
systemctl start caddy >/dev/null 2>&1 || true
# Caddy's settings (+ the "reconnecting" page) and the ssh keep-alive for the laptop tunnel
bash deploy/vultr/gateway.sh "$DOMAIN"
ufw allow OpenSSH >/dev/null; ufw allow 80/tcp >/dev/null; ufw allow 443/tcp >/dev/null; ufw --force enable >/dev/null

say "8/8 The VisionSentinel service"
cp deploy/vultr/visionsentinel.service /etc/systemd/system/visionsentinel.service
systemctl daemon-reload
systemctl enable visionsentinel >/dev/null 2>&1
systemctl restart visionsentinel
sleep 3
systemctl --no-pager --lines=5 status visionsentinel || true

echo
echo "Main page:   https://$DOMAIN   (detection: /dashboard, the QR code full screen: /join)"
echo "Mode:        $(env_get VS_MODE)   (change it: bash $APP/deploy/vultr/mode.sh present | live | demo)"
echo "Logs:        journalctl -u visionsentinel -f"
echo "Clips:       $(ls data/videos/*.mp4 2>/dev/null | wc -l) in $APP/data/videos (copy them from the laptop with scp)"
if [ "$GPU" = 0 ] && [ -z "$(env_get GEMINI_API_KEY)" ]; then
  echo "!! No GEMINI_API_KEY: nothing checks the incidents, so no volunteer gets an alert."
  echo "   Run this script again to type it, or: nano $APP/.env, then systemctl restart visionsentinel"
fi
[ -n "$(env_get VS_OPERATOR_PASSWORD)" ] || echo "Tip: set VS_OPERATOR_PASSWORD, so only you can press Start and edit the zones."
