#!/usr/bin/env bash
# launch-ling-fast.sh - Ling-3.2-air Maya-L IQ3_S on the ling-fast engine (fork of Project Maya's maya-ling).
# Copy ling-fast.example.json to ling-fast.json and set the paths first (the easiest way to get a working config is
# Project Maya's own setup: ./maya.sh --setup --backend hip --model ling-3.2-air-maya-l, then point "exe" at
# build-fast/maya-ling and add "--prefill-chunk", "16384" to "args").
# usage: [PORT=8080] launch-ling-fast.sh start|stop|status
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../.." && pwd)
PORT=${PORT:-8080}; LOG=${LOG:-$ROOT/ling-fast-server.log}; PIDF=$ROOT/.ling-fast.pid
case "${1:-start}" in
  start)
    [ -f "$HERE/ling-fast.json" ] || { echo "no $HERE/ling-fast.json (copy ling-fast.example.json and set the paths)"; exit 2; }
    ss -ltn | grep -q ":$PORT " && { echo "port $PORT busy"; exit 3; }
    cd "$ROOT" || exit 6
    # draft head over a 16384-token list (seed list + the tokens of the conversation); same answers, faster drafts. 0 = full head
    export LINGFAST_DRAFT_VOCAB="${LINGFAST_DRAFT_VOCAB:-16384,$HERE/draft-vocab-ids.txt}"
    setsid nohup .venv/bin/python maya.py --config "$HERE/ling-fast.json" --port "$PORT" >> "$LOG" 2>&1 < /dev/null &
    echo $! > "$PIDF"; echo "started ling-fast pid $(cat "$PIDF"), log $LOG" ;;
  stop)
    if [ -f "$PIDF" ]; then kill -TERM -- -"$(cat "$PIDF")" 2>/dev/null || kill -TERM "$(cat "$PIDF")" 2>/dev/null; fi
    for _ in $(seq 1 30); do ss -ltn | grep -q ":$PORT " || break; sleep 1; done
    pkill -TERM -f "[b]uild-fast/maya-ling --serve" 2>/dev/null; rm -f "$PIDF"; echo stopped ;;
  status) curl -s -o /dev/null -w "health %{http_code}\n" -m 3 "http://127.0.0.1:$PORT/health" ;;
  *) echo "usage: $0 start|stop|status"; exit 2 ;;
esac
