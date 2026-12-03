#!/usr/bin/env bash
# dsweep.sh "POLICY" "GATE" : answer-speed bench (no prompt-reading part) under a draft policy
cd ~/ling-fast || exit 1
tools/run.sh stop >/dev/null
if [ -n "$1" ]; then export LINGFAST_DRAFT_POLICY="$1"; fi
if [ -n "$2" ]; then export LINGFAST_LOOKUP_GATE="$2"; fi
LINGFAST_STAT=1 ENGINE_ARGS="--prefill-chunk 16384" tools/run.sh start fast >/dev/null 2>&1
for rep in 1 2; do SKIP_PREFILL=1 PORT=18190 python3 bench.py 2>&1 | grep pooled | awk '{printf "%s ", $5}'; done
echo " <- code prose code prose  [policy=$1 gate=$2]"
