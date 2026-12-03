#!/usr/bin/env bash
# ling-fast test server on :18190.  run.sh start [stock|fast] | stop | status.  Env passes through to the engine.
set -uo pipefail
PORT=18190; D=$HOME/ling-fast; PIDF=$D/.server.pid
case "${1:-status}" in
  start)
    which=${2:-fast}
    others=$(ps --no-headers -eo rss,args --sort=-rss | awk '$1>4000000 && !/ling-fast/ {print}' | head -3)
    [ -n "$others" ] && { echo "another model is loaded on this node, not starting:"; echo "$others" | cut -c1-150; exit 4; }
    ss -ltn | grep -q ":$PORT " && { echo "port $PORT busy"; exit 3; }
    exe=$D/engine/build-fast/maya-ling; [ "$which" = stock ] && exe=$D/engine/build-stock/maya-ling   # (a copy of build-hip: the launcher recompiles build-hip when the source tree differs)
    sed -e "s#\"exe\": \"[^\"]*\"#\"exe\": \"$exe\"#" $D/stock.json > $D/run.json
    [ -n "${ENGINE_ARGS:-}" ] && python3 -c "
import json,sys,os
p='$D/run.json'; d=json.load(open(p)); d['args']+=os.environ['ENGINE_ARGS'].split(); json.dump(d,open(p,'w'),indent=1)"
    cd $D/engine || exit 6
    setsid nohup .venv/bin/python maya.py --config $D/run.json --port $PORT ${EXTRA:-} > $D/logs/server.log 2>&1 < /dev/null &
    echo $! > $PIDF
    for _ in $(seq 1 150); do curl -s -m 2 -o /dev/null http://127.0.0.1:$PORT/v1/models && { echo "ready ($which)"; exit 0; }; sleep 2; done
    echo "not ready"; tail -5 $D/logs/server.log; exit 5 ;;
  stop)
    pkill -TERM -f "maya.py --config $D/" 2>/dev/null
    for _ in $(seq 1 40); do ss -ltn | grep -q ":$PORT " || break; sleep 1; done
    pkill -TERM -f "ling-fast/engine/build-[a-z]*/maya-ling" 2>/dev/null; sleep 1; echo stopped ;;
  status) curl -s -o /dev/null -w "health %{http_code}\n" -m 3 http://127.0.0.1:$PORT/v1/models ;;
esac
