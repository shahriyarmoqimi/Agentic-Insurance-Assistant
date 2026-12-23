#!/usr/bin/env bash
# Starts the hardened FastAPI Sidecar (Article Q&A + Sodor-Yar v2 VLM) AND exposes it
# over HTTPS so ANYONE visiting your GitHub Pages website can upload images to Sodor-Yar
# and ask questions about the articles using this laptop's GPU.
#
# Supports:
#   --provider auto          (default) Try zrok2 first (if installed & enabled), then Cloudflare HTTP/2, then localhost.run
#   --provider zrok          zrok2 public share (~18x faster than localhost.run, 5-10 GB/day free tier)
#   --provider cloudflare    Cloudflare Quick Tunnel only (verifies HTTP 200 before reporting ready)
#   --provider localhostrun  Instant HTTPS via ssh -> localhost.run (works even when VPN blocks port 7844)
#
# Usage:
#   ./scripts/start_public_tunnel.sh --demo-key "bimeh2026"
#   ./scripts/start_public_tunnel.sh --provider localhostrun --demo-key "bimeh2026"
#
# Press Ctrl+C to cleanly shut down both the tunnel and the local FastAPI server.
set -euo pipefail

DEMO_KEY=""
RATE_LIMIT=26
PORT=8000
PROVIDER="auto"
PROTOCOL="http2"
GITHUB_PAGES_URL="https://shahriyarmoqimi.github.io/Agentic-Insurance-Assistant/"
UPDATE_CONFIG=false

while [[ $# -gt 0 ]]; do
  case "$1" in
    --demo-key) DEMO_KEY="${2:-}"; shift 2 ;;
    --rate-limit) RATE_LIMIT="${2:-6}"; shift 2 ;;
    --port) PORT="${2:-8000}"; shift 2 ;;
    --provider) PROVIDER="${2:-auto}"; shift 2 ;;
    --protocol) PROTOCOL="${2:-http2}"; shift 2 ;;
    --pages-url) GITHUB_PAGES_URL="${2:-$GITHUB_PAGES_URL}"; shift 2 ;;
    --update-config) UPDATE_CONFIG=true; shift ;;
    -h|--help)
      echo "Usage: $0 [--demo-key CODE] [--provider auto|zrok|cloudflare|localhostrun] [--protocol http2|quic|auto] [--rate-limit N] [--port PORT] [--pages-url URL] [--update-config]"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

case "$PROVIDER" in
  auto|zrok|zrok2|cloudflare|localhostrun) ;;
  *) echo "Invalid --provider '$PROVIDER'. Use: auto, zrok, cloudflare, or localhostrun." >&2; exit 1 ;;
esac
[[ "$PROVIDER" == "zrok2" ]] && PROVIDER="zrok"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VENV_PY="$REPO_ROOT/.venv/bin/python"

if [[ ! -x "$VENV_PY" ]]; then
  echo "Error: Python .venv not found at $VENV_PY" >&2
  exit 1
fi

ZROK_BIN="$(command -v zrok2 || true)"
if [[ -z "$ZROK_BIN" && -x "$HOME/.local/bin/zrok2" ]]; then
  ZROK_BIN="$HOME/.local/bin/zrok2"
fi
CF_BIN="$(command -v cloudflared || true)"
if [[ -z "$CF_BIN" && -x "$HOME/.local/bin/cloudflared" ]]; then
  CF_BIN="$HOME/.local/bin/cloudflared"
fi
SSH_BIN="$(command -v ssh || true)"

if [[ "$PROVIDER" == "zrok" && -z "$ZROK_BIN" ]]; then
  echo "Error: 'zrok2' not found. Install zrok2 or add ~/.local/bin to PATH." >&2
  exit 1
fi
if [[ "$PROVIDER" == "cloudflare" && -z "$CF_BIN" ]]; then
  echo "Error: 'cloudflared' not found." >&2
  exit 1
fi
if [[ "$PROVIDER" == "localhostrun" && -z "$SSH_BIN" ]]; then
  echo "Error: 'ssh' not found (required for localhost.run)." >&2
  exit 1
fi
if [[ "$PROVIDER" == "auto" && -z "$ZROK_BIN" && -z "$CF_BIN" && -z "$SSH_BIN" ]]; then
  echo "Error: None of 'zrok2', 'cloudflared', or 'ssh' found." >&2
  exit 1
fi

if curl -fsS --max-time 1 "http://127.0.0.1:$PORT/api/v1/health" >/dev/null 2>&1; then
  echo "Error: A server is already listening on http://127.0.0.1:$PORT." >&2
  echo "Stop the previous instance first (Ctrl+C), or pass --port <other-port>." >&2
  exit 1
fi

export OLLAMA_HOST="${OLLAMA_HOST:-http://127.0.0.1:11434}"
export DEMO_ACCESS_KEY="$DEMO_KEY"
export LLM_RATE_LIMIT_PER_MIN="$RATE_LIMIT"
export LLM_MAX_CONCURRENT="1"
export ALLOW_PUBLIC_MEMORY_REVIEW="false"

TMP_DIR="$(mktemp -d)"
TUNNEL_LOG="$TMP_DIR/tunnel.log"
API_PID=""
TUNNEL_PID=""

cleanup() {
  echo ""
  echo "Stopping public tunnel and local sidecar..."
  [[ -n "$TUNNEL_PID" ]] && kill "$TUNNEL_PID" 2>/dev/null || true
  [[ -n "$API_PID" ]] && kill "$API_PID" 2>/dev/null || true
  rm -rf "$TMP_DIR"
  echo "Stopped cleanly. Remote visitors will automatically fall back to browser-native mode."
}
trap cleanup EXIT INT TERM

verify_public_health() {
  local base_url="$1"
  local attempts="${2:-8}"
  local curl_extra=()
  if [[ "$base_url" == *".zrok.io"* ]]; then
    curl_extra+=(-H "skip_zrok_interstitial: true")
  fi
  for _ in $(seq 1 "$attempts"); do
    local code
    code="$(curl -sS -o /dev/null -w "%{http_code}" --max-time 10 "${curl_extra[@]}" "$base_url/api/v1/health" 2>/dev/null || echo "000")"
    if [[ "$code" == "200" ]]; then
      return 0
    fi
    sleep 2
  done
  return 1
}

try_zrok() {
  [[ -z "$ZROK_BIN" ]] && return 1
  local status_out
  status_out="$("$ZROK_BIN" status 2>&1 || true)"
  if echo "$status_out" | grep -q "To create a local environment"; then
    echo "  zrok2 is installed but not enabled. Run: $ZROK_BIN enable <your_account_token>"
    return 1
  fi

  local host=""
  local url=""
  for attempt in 1 2 3; do
    : >"$TUNNEL_LOG"
    echo "[2/3] Starting zrok2 public share (attempt $attempt/3)..."
    "$ZROK_BIN" share public --headless "http://127.0.0.1:$PORT" >"$TUNNEL_LOG" 2>&1 &
    TUNNEL_PID=$!

    host=""
    for _ in $(seq 1 50); do
      if ! kill -0 "$TUNNEL_PID" 2>/dev/null; then
        echo "  zrok2 exited early on attempt $attempt (tail log):"
        tail -n 5 "$TUNNEL_LOG" >&2 || true
        TUNNEL_PID=""
        break
      fi
      host="$(grep -Eo '[a-zA-Z0-9-]+\.shares\.zrok\.io' "$TUNNEL_LOG" | head -n 1 || true)"
      if [[ -z "$host" ]]; then
        host="$(grep -Eo 'https://[a-zA-Z0-9.-]+\.zrok\.io' "$TUNNEL_LOG" | grep -v 'api' | sed 's|^https://||' | head -n 1 || true)"
      fi
      if [[ -n "$host" ]]; then
        break
      fi
      sleep 0.5
    done
    if [[ -n "$host" ]]; then
      break
    fi
    [[ -n "$TUNNEL_PID" ]] && kill "$TUNNEL_PID" 2>/dev/null || true
    [[ -n "$TUNNEL_PID" ]] && wait "$TUNNEL_PID" 2>/dev/null || true
    TUNNEL_PID=""
    sleep 2
  done

  if [[ -z "$host" ]]; then
    echo "  zrok2 could not establish a public share after 3 attempts."
    return 1
  fi

  url="https://$host"
  echo "  Verifying live HTTPS reachability for $url ..."
  if ! verify_public_health "$url" 8; then
    echo "  zrok2 share failed live HTTP 200 check."
    kill "$TUNNEL_PID" 2>/dev/null || true
    wait "$TUNNEL_PID" 2>/dev/null || true
    TUNNEL_PID=""
    return 1
  fi

  TUNNEL_URL="$url"
  ACTIVE_PROVIDER="zrok2"
  return 0
}

try_cloudflare() {
  [[ -z "$CF_BIN" ]] && return 1
  : >"$TUNNEL_LOG"
  echo "[2/3] Starting Cloudflare Quick Tunnel (protocol=$PROTOCOL, IPv4)..."
  "$CF_BIN" tunnel --no-autoupdate --protocol "$PROTOCOL" --edge-ip-version 4 --metrics 127.0.0.1:0 --url "http://127.0.0.1:$PORT" >"$TUNNEL_LOG" 2>&1 &
  TUNNEL_PID=$!

  local url=""
  local registered=""
  for _ in $(seq 1 50); do
    if ! kill -0 "$TUNNEL_PID" 2>/dev/null; then
      echo "  Cloudflare exited early."
      TUNNEL_PID=""
      return 1
    fi
    [[ -z "$url" ]] && url="$(grep -Eo 'https://[a-z0-9-]+\.trycloudflare\.com' "$TUNNEL_LOG" | head -n 1 || true)"
    [[ -z "$registered" ]] && registered="$(grep -m1 'Registered tunnel connection' "$TUNNEL_LOG" || true)"
    if [[ -n "$url" && -n "$registered" ]]; then
      break
    fi
    sleep 0.5
  done

  if [[ -z "$url" || -z "$registered" ]]; then
    echo "  Cloudflare could not register edge connection (port 7844 QUIC/TLS may be blocked by VPN/ISP)."
    kill "$TUNNEL_PID" 2>/dev/null || true
    wait "$TUNNEL_PID" 2>/dev/null || true
    TUNNEL_PID=""
    return 1
  fi

  echo "  Verifying live HTTPS reachability for $url ..."
  if ! verify_public_health "$url" 6; then
    echo "  Cloudflare hostname failed live HTTP 200 check (likely HTTP 530 / Error 1033)."
    kill "$TUNNEL_PID" 2>/dev/null || true
    wait "$TUNNEL_PID" 2>/dev/null || true
    TUNNEL_PID=""
    return 1
  fi

  TUNNEL_URL="$url"
  ACTIVE_PROVIDER="cloudflare"
  return 0
}

try_localhostrun() {
  [[ -z "$SSH_BIN" ]] && return 1
  : >"$TUNNEL_LOG"
  echo "[2/3] Starting localhost.run HTTPS tunnel via SSH..."
  "$SSH_BIN" \
    -o StrictHostKeyChecking=accept-new \
    -o ServerAliveInterval=15 \
    -o ServerAliveCountMax=3 \
    -o ExitOnForwardFailure=yes \
    -o ConnectTimeout=10 \
    -R "80:127.0.0.1:$PORT" \
    nokey@localhost.run >"$TUNNEL_LOG" 2>&1 &
  TUNNEL_PID=$!

  local url=""
  for _ in $(seq 1 40); do
    if ! kill -0 "$TUNNEL_PID" 2>/dev/null; then
      echo "  localhost.run SSH exited early. Tail log:"
      tail -n 10 "$TUNNEL_LOG" >&2 || true
      TUNNEL_PID=""
      return 1
    fi
    url="$(grep -Eo 'https://[a-z0-9.-]+\.lhr\.life' "$TUNNEL_LOG" | head -n 1 || true)"
    if [[ -n "$url" ]]; then
      break
    fi
    sleep 0.5
  done

  if [[ -z "$url" ]]; then
    echo "  Could not detect localhost.run URL."
    kill "$TUNNEL_PID" 2>/dev/null || true
    wait "$TUNNEL_PID" 2>/dev/null || true
    TUNNEL_PID=""
    return 1
  fi

  echo "  Verifying live HTTPS reachability for $url ..."
  if ! verify_public_health "$url" 6; then
    echo "  localhost.run URL failed live HTTP 200 check."
    kill "$TUNNEL_PID" 2>/dev/null || true
    wait "$TUNNEL_PID" 2>/dev/null || true
    TUNNEL_PID=""
    return 1
  fi

  TUNNEL_URL="$url"
  ACTIVE_PROVIDER="localhost.run"
  return 0
}

cd "$REPO_ROOT"
echo "[1/3] Starting hardened FastAPI Sidecar on http://127.0.0.1:$PORT..."
"$VENV_PY" -m uvicorn bimeh_ai.api.main:app --host 127.0.0.1 --port "$PORT" &
API_PID=$!

READY=false
for _ in $(seq 1 40); do
  if ! kill -0 "$API_PID" 2>/dev/null; then
    echo "Error: FastAPI sidecar exited early." >&2
    exit 1
  fi
  if curl -fsS "http://127.0.0.1:$PORT/api/v1/health" >/dev/null 2>&1; then
    READY=true
    break
  fi
  sleep 0.5
done
if [[ "$READY" != "true" ]]; then
  echo "Error: FastAPI sidecar did not become healthy on port $PORT." >&2
  exit 1
fi

HEALTH_SUMMARY="$(curl -fsS "http://127.0.0.1:$PORT/api/v1/health" | "$VENV_PY" -c "import sys,json; h=json.load(sys.stdin); print(f\"chat={h.get('default_model')} | vision={h.get('vision_model')} (ready={h.get('vision_available')}) | ollama={h.get('ollama_connected')} | auth={h.get('auth_required')}\")")"
echo "  Sidecar OK | $HEALTH_SUMMARY"

TUNNEL_URL=""
ACTIVE_PROVIDER=""
if [[ "$PROVIDER" == "zrok" ]]; then
  try_zrok || {
    echo "Error: zrok2 could not establish a live HTTP 200 public share." >&2
    exit 1
  }
elif [[ "$PROVIDER" == "cloudflare" ]]; then
  try_cloudflare || {
    echo "Error: Cloudflare tunnel could not establish a live HTTP 200 connection." >&2
    echo "Tip: Your VPN/ISP may be blocking port 7844. Re-run with: $0 --provider zrok --demo-key \"$DEMO_KEY\"" >&2
    exit 1
  }
elif [[ "$PROVIDER" == "localhostrun" ]]; then
  try_localhostrun || {
    echo "Error: localhost.run SSH tunnel failed." >&2
    exit 1
  }
else
  if ! try_zrok; then
    echo "  Falling back to Cloudflare Quick Tunnel..."
    if ! try_cloudflare; then
      echo "  Falling back to localhost.run (SSH HTTPS tunnel)..."
      try_localhostrun || {
        echo "Error: zrok2, Cloudflare Tunnel, and localhost.run all failed." >&2
        exit 1
      }
    fi
  fi
fi

echo "[3/3] Public HTTPS tunnel verified (HTTP 200 OK via $ACTIVE_PROVIDER)!"

SHARE_URL="$("$VENV_PY" - "$GITHUB_PAGES_URL" "$TUNNEL_URL" "$DEMO_KEY" <<'PY'
import sys, urllib.parse
pages, api, key = sys.argv[1], sys.argv[2], sys.argv[3]
qs = f"api={urllib.parse.quote(api, safe='')}"
if key:
    qs += f"&key={urllib.parse.quote(key, safe='')}"
sep = "&" if "?" in pages else "?"
print(f"{pages}{sep}{qs}")
PY
)"

if [[ "$UPDATE_CONFIG" == "true" ]]; then
  "$VENV_PY" - "$REPO_ROOT" "$TUNNEL_URL" "$DEMO_KEY" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
url, key = sys.argv[2], sys.argv[3]
cfg = {"public_api_url": url, "require_key": bool(key)}
for rel in ("frontend/public/runtime_config.json", "docs/runtime_config.json"):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
PY
  echo "  Updated docs/runtime_config.json & frontend/public/runtime_config.json"
fi

echo ""
echo "=================================================================="
echo " LIVE LAPTOP GPU TUNNEL READY ($ACTIVE_PROVIDER — HTTP 200 VERIFIED)"
echo "=================================================================="
echo " Tunnel API : $TUNNEL_URL"
echo " Share Link : $SHARE_URL"
echo " Rate Limit : $RATE_LIMIT GPU req/min/IP | Max Concurrent: 1"
echo " Auth Mode  : $( [[ -n "$DEMO_KEY" ]] && echo 'Passcode required (X-Demo-Key)' || echo 'Open link (no passcode)' )"
echo " Keep this laptop awake and plugged in while visitors use the GPU."
echo " Press Ctrl+C to stop both the tunnel and local API cleanly."
echo "=================================================================="

while kill -0 "$API_PID" 2>/dev/null && kill -0 "$TUNNEL_PID" 2>/dev/null; do
  sleep 2
done
