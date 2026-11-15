#!/usr/bin/env bash
# The server's public side, set up again after a change (run as root; setup.sh and mode.sh call it):
#   - Caddy: https://<domain> -> 127.0.0.1:8080, and the "reconnecting" page (offline.html) when nothing answers;
#   - sshd: drops dead connections after ~45 s, so a laptop tunnel that lost its network frees port 8080 quickly
#     and the laptop's next try gets it (without this a dead tunnel can hold the port for hours).
#   bash /opt/visionsentinel/deploy/vultr/gateway.sh ["name1, name2"]
# The names (e.g. "visionsentinel.duckdns.org, 80-240-29-128.sslip.io": mobile networks in Romania block sslip.io) are
# remembered in .env as VS_DOMAIN, so a later call without names (mode.sh does that) keeps them; VS_PUBLIC_URL (the QR
# code, the pushes) becomes the first name. Without any: VS_DOMAIN, else the name of VS_PUBLIC_URL, else <ip>.sslip.io.
set -euo pipefail
APP=/opt/visionsentinel
cd "$APP"
env_get() { grep -E "^$1=" .env 2>/dev/null | tail -1 | cut -d= -f2- | tr -d '\r"' || true; }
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
DOMAIN=$(printf '%s' "${1:-}" | tr -d " '\"")
if [ -n "$DOMAIN" ]; then
  env_set VS_DOMAIN "$DOMAIN"
  env_set VS_PUBLIC_URL "https://${DOMAIN%%,*}"
  chown vs:vs .env 2>/dev/null || true
else
  DOMAIN=$(env_get VS_DOMAIN | tr -d " '")
fi
if [ -z "$DOMAIN" ]; then
  DOMAIN=$(env_get VS_PUBLIC_URL | sed -e 's|^https\?://||' -e 's|/.*$||')
fi
if [ -z "$DOMAIN" ]; then
  IP=$(hostname -I | awk '{print $1}')
  DOMAIN="${IP//./-}.sslip.io"
fi
SITE="${DOMAIN//,/, }"
chmod 644 deploy/vultr/offline.html 2>/dev/null || true
sed -e "s|{DOMAIN}|$SITE|" -e "s|{APP}|$APP|" deploy/vultr/Caddyfile > /etc/caddy/Caddyfile.new
if caddy validate --adapter caddyfile --config /etc/caddy/Caddyfile.new >/dev/null 2>&1; then
  mv /etc/caddy/Caddyfile.new /etc/caddy/Caddyfile
  systemctl reload caddy 2>/dev/null || systemctl restart caddy
  echo "Caddy: https://$SITE -> 127.0.0.1:8080, /live/ -> 127.0.0.1:8081 (+ the reconnecting page)"
else
  caddy validate --adapter caddyfile --config /etc/caddy/Caddyfile.new || true
  rm -f /etc/caddy/Caddyfile.new
  echo "!! the new Caddy settings are not valid (above); the old ones stay"
fi
mkdir -p /etc/ssh/sshd_config.d
cat > /etc/ssh/sshd_config.d/60-visionsentinel.conf <<'EOF'
# VisionSentinel: notice dead connections (a laptop tunnel whose network dropped) within ~45 s
ClientAliveInterval 15
ClientAliveCountMax 3
EOF
if sshd -t 2>/dev/null; then
  systemctl reload ssh 2>/dev/null || systemctl reload sshd 2>/dev/null || true
  echo "sshd: dead connections are closed after ~45 s"
else
  rm -f /etc/ssh/sshd_config.d/60-visionsentinel.conf
  echo "!! sshd did not accept the keep-alive settings; left as it was"
fi
