#!/usr/bin/env bash
# What the cloud server plays (run by visionsentinel.service; the settings come from /opt/visionsentinel/.env).
# One source at a time:
#   VS_MODE=present  the presentation: one clip (VS_PRESENT_CLIP) that waits for Start on the main page and alerts
#                    every signed-up volunteer (marked DEMO); the result stays on screen VS_PRESENT_LINGER seconds,
#                    then the clip waits for Start again
#   VS_MODE=live     the live camera in VS_CAMERA; when it is offline, one round of the clips, then it tries again
#   VS_MODE=demo     the test clips in data/videos, one after another, forever (default)
# Switch with:  bash /opt/visionsentinel/deploy/vultr/mode.sh present | live | demo | restart
# `start.sh live-page` (visionsentinel-live.service): the live Giroc camera on 127.0.0.1:8081, shown at /live/ on the
# same site while the main page is the laptop's demo (mode.sh laptop), whatever VS_MODE says.
set -uo pipefail
cd /opt/visionsentinel
PY=.venv/bin/python
PAGE="${1:-}"
PORT=8080
[ "$PAGE" = live-page ] && PORT=8081
COMMON=(--web --host 127.0.0.1 --port "$PORT" --no-video
        --host-label "${VS_HOST_LABEL:-a Vultr cloud GPU}"
        --model "${VS_MODEL:-models/yolo26m.pt}" --imgsz "${VS_IMGSZ:-1280}")
if [ -n "${VS_FPS:-}" ]; then COMMON+=(--target-fps "$VS_FPS"); fi
# the picture sent to the browsers over the internet: smaller and lighter than what the analysis uses
# (1280x720 at full quality ~13 Mbit/s at 10 fps; 960 px at quality 70 ~5 Mbit/s). 0 = full size.
COMMON+=(--stream-width "${VS_STREAM_WIDTH:-960}" --stream-quality "${VS_STREAM_QUALITY:-70}")
# the AI check: VS_AI=gemini = no local model (a CPU server), Gemini alone; auto = the local model when Ollama exists
case "${VS_AI:-auto}" in
  gemini) COMMON+=(--no-vlm) ;;
  auto) command -v ollama >/dev/null || COMMON+=(--no-vlm) ;;
esac

demo_round() {
  shopt -s nullglob
  # shellcheck disable=SC2206 - a list of paths or globs, separated by spaces
  local clips=(${VS_DEMO_CLIPS:-data/videos/*.mp4})
  if [ ${#clips[@]} -eq 0 ]; then
    echo "[demo] no clips in data/videos - copy them from the laptop with scp (see the README, 'Cloud')"
    sleep 60
    return
  fi
  for c in "${clips[@]}"; do
    echo "[demo] playing $c"
    "$PY" -m visionsentinel.run --source "$c" --linger "${VS_DEMO_LINGER:-60}" "${COMMON[@]}" || sleep 5
  done
}

present() {
  local clip="${VS_PRESENT_CLIP:-data/videos/accident.mp4}"
  local extra=()
  if [ ! -f "$clip" ]; then
    echo "[present] $clip is missing - copy it from the laptop with scp (see the README, 'Cloud')"
    sleep 60
    return
  fi
  if [ -n "${VS_PRESENT_SECONDS:-}" ]; then extra+=(--max-seconds "$VS_PRESENT_SECONDS"); fi
  echo "[present] $clip is ready: it starts when someone presses Start on the main page"
  "$PY" -m visionsentinel.run --source "$clip" --community-demo --linger "${VS_PRESENT_LINGER:-1800}" \
    "${extra[@]}" "${COMMON[@]}" || sleep 5
}

if [ "$PAGE" = live-page ]; then
  # the camera only: no demo clips when it is offline (the run reconnects by itself), no volunteer alerts (the demo on
  # the main page has the volunteers), a link back to the demo instead of a link to itself
  while true; do
    t0=$(date +%s)
    "$PY" -m visionsentinel.run --camera "${VS_CAMERA:-configs/cameras/giroc_cam04.yaml}" --no-community \
      --live-url "" --demo-url "${VS_LIVE_PAGE_DEMO_URL:-/dashboard}" "${COMMON[@]}"
    # it stopped at once (no public stream on the camera's page): ask the page again in 2 min, not 30 s
    wait=30; [ $(( $(date +%s) - t0 )) -lt 60 ] && wait=120
    echo "[live-page] the camera run stopped; again in $wait s"
    sleep "$wait"
  done
fi

while true; do
  case "${VS_MODE:-demo}" in
    present) present ;;
    live)
      "$PY" -m visionsentinel.run --camera "${VS_CAMERA:-configs/cameras/giroc_cam04.yaml}" "${COMMON[@]}"
      echo "[live] the camera stopped or is offline; playing the demo clips, then trying again"
      demo_round ;;
    *) demo_round ;;
  esac
done
