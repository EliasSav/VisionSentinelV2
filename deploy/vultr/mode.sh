#!/usr/bin/env bash
# What the server plays, switched with one command (run as root on the server):
#   bash /opt/visionsentinel/deploy/vultr/mode.sh present   the presentation clip: waits for Start on the main page
#   bash /opt/visionsentinel/deploy/vultr/mode.sh live      the live Giroc camera
#   bash /opt/visionsentinel/deploy/vultr/mode.sh demo      all the clips in data/videos, in a loop
#   bash /opt/visionsentinel/deploy/vultr/mode.sh laptop    the server hosts the site: the demo runs on the laptop
#                                                           (GPU + Ollama, through an ssh tunnel), and the server
#                                                           analyses the live Giroc camera, shown at /live/
#   bash /opt/visionsentinel/deploy/vultr/mode.sh live-page off | on   stop / start that live page (its stream costs
#                                                           data: tens of GB a day)
#   bash /opt/visionsentinel/deploy/vultr/mode.sh restart   the same mode from the start (a fresh demo for the next jury)
#   bash /opt/visionsentinel/deploy/vultr/mode.sh           shows the current mode
set -euo pipefail
cd /opt/visionsentinel
usage="Usage: bash $0 present | live | demo | laptop | live-page on|off | restart"
LIVE=visionsentinel-live
live_unit() {  # install / refresh the live page's service (a copy of the file in deploy/vultr)
  local src=deploy/vultr/$LIVE.service dst=/etc/systemd/system/$LIVE.service
  if ! cmp -s "$src" "$dst"; then cp "$src" "$dst"; systemctl daemon-reload; fi
}
live_page() {
  if [ "$1" = on ]; then
    live_unit
    systemctl enable "$LIVE" >/dev/null 2>&1 || true
    systemctl restart "$LIVE"
  else
    systemctl disable --now "$LIVE" >/dev/null 2>&1 || true
  fi
}
sed -i 's/\r$//' .env 2>/dev/null || true  # Windows line ends would break the value
cur=$(grep -E '^VS_MODE=' .env 2>/dev/null | tail -1 | cut -d= -f2- || true)
set_mode() {
  if grep -q '^VS_MODE=' .env; then sed -i "s/^VS_MODE=.*/VS_MODE=$1/" .env; else echo "VS_MODE=$1" >> .env; fi
  chown vs:vs .env
}
case "${1:-}" in
  present|live|demo)
    set_mode "$1"
    live_page off  # the server's processor goes to its own analysis (mode live shows Giroc on the main page anyway)
    systemctl enable visionsentinel >/dev/null 2>&1 || true
    systemctl restart visionsentinel
    echo "Now: $1 (was ${cur:-demo}). Logs: journalctl -u visionsentinel -f" ;;
  laptop)
    set_mode laptop
    # the server's own analysis stops (also after a reboot), so port 8080 is free for the laptop's tunnel;
    # Caddy keeps serving https://<this server> and forwards it to whatever listens on 127.0.0.1:8080
    systemctl disable --now visionsentinel >/dev/null 2>&1 || true
    bash "$(dirname "$(readlink -f "$0")")/gateway.sh" >/dev/null 2>&1 || true  # reconnecting page + ssh keep-alive
    live_page on
    site=$(grep -E '^VS_PUBLIC_URL=' .env | tail -1 | cut -d= -f2-)
    ip=$(hostname -I | awk '{print $1}')
    name=${site#https://}; name=${name%%/*}
    dom=""; case "$name" in ""|*sslip.io) ;; *) dom=" -Domain $name" ;; esac
    echo "Now: laptop (was ${cur:-demo}). ${site:-The site}: the demo from the laptop; ${site:-}/live/ = the Giroc"
    echo "camera, analysed here (logs: journalctl -u $LIVE -f; stop it: bash $0 live-page off)."
    echo "On the laptop (PowerShell, project folder):"
    echo "  powershell -ExecutionPolicy Bypass -File deploy\\vultr\\laptop.ps1 -Server $ip$dom"
    echo "  (it opens the tunnel in its own window, reconnecting by itself, and starts the analysis with the GPU + Ollama)"
    echo "Back to the server's own analysis: bash $0 present" ;;
  live-page)
    case "${2:-}" in
      on) live_page on; echo "The live Giroc camera page is on: /live/ (logs: journalctl -u $LIVE -f)" ;;
      off) live_page off; echo "The live Giroc camera page is off." ;;
      *) echo "$usage"; exit 1 ;;
    esac ;;
  restart)
    if [ "$cur" = laptop ]; then
      echo "Mode laptop: the analysis runs on the laptop, restart it there (Ctrl+C, then the same command)."
    else
      systemctl restart visionsentinel
      echo "Started again: ${cur:-demo}"
    fi ;;
  "")
    lp=$(systemctl is-active "$LIVE" 2>/dev/null || true)
    echo "Now: ${cur:-demo}; live Giroc page (/live/): ${lp:-inactive}. $usage" ;;
  *)
    echo "Unknown mode '$1'. $usage"
    exit 1 ;;
esac
