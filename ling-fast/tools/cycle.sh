#!/usr/bin/env bash
# cycle.sh [build] : stop, (rebuild), start fast with current env, run cold prompt probes ($PROBES, default "3500 14000"),
# print the timers of the biggest prompt block.
cd ~/ling-fast || exit 1
tools/run.sh stop >/dev/null
if [ "${1:-}" = build ]; then
  ( cd engine && cmake --build build-fast --target maya-ling -j 16 2>&1 | grep -E "rror:|undefined reference" | head -20 )
fi
: > engine/maya-ling-3.2-air-maya-l.log
tools/run.sh start ${WHICH:-fast} || exit 2
for n in ${PROBES:-3500 14000}; do python3 tools/pf.py 18190 $n; done
L=engine/maya-ling-3.2-air-maya-l.log
grep -E "keeps .* expanded|ling prompt: tok=" $L | cut -c1-110
if [ "${LINGFAST_PROF:-0}" = 1 ]; then
  awk '/^lfprof prefill/{blk=""; keep=1} keep&&/^lfprof/{blk=blk $0 "\n"} /^ling prompt: tok=/{ split($3,a,"="); if (a[2]+0>best){best=a[2]+0; out=blk} keep=0} END{printf "%s", out}' $L
fi
