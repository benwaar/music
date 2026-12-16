#!/bin/bash
# start.sh — launch the openDAW dev server (Node 23) with Eno State ZX.
# Usage: ./start.sh [--debug]
#   --debug  also open Chrome with remote debugging on :9222 + DevTools
#            (separate profile, so it never touches your normal Chrome)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
DAW="${OPENDAW_DIR:-$HERE/../../../../../_tools/openDAW}"
LOG=/tmp/opendaw-dev.log
PORT=8080

source ~/.nvm/nvm.sh
nvm use 23 >/dev/null

if lsof -iTCP:$PORT -sTCP:LISTEN >/dev/null 2>&1; then
  echo "dev server already on :$PORT"
else
  echo "starting dev server (log: $LOG)..."
  # redirect the whole subshell (not just npm): otherwise it keeps our stdout open and `| tail` never sees EOF
  (cd "$DAW" && exec nohup npm run dev:studio) > "$LOG" 2>&1 < /dev/null &
  until curl -sk -o /dev/null "https://localhost:$PORT"; do sleep 1; done
fi
echo "ready: https://localhost:$PORT"

if [[ "${1:-}" == "--debug" ]]; then
  open -na "Google Chrome" --stdin /dev/null --stdout /dev/null --stderr /dev/null --args \
    --remote-debugging-port=9222 \
    --user-data-dir=/tmp/opendaw-chrome \
    --ignore-certificate-errors \
    --auto-open-devtools-for-tabs \
    "https://localhost:$PORT"
  echo "Chrome debug port: 9222"
fi
echo "logs: tail -f $LOG"
