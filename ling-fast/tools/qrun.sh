#!/usr/bin/env bash
# qrun.sh NAME BIN [env...] : replay every qset/ids/ids-*.txt through BIN's command line (no drafting, greedy, 32 tokens),
# logits to qset/NAME/N.bin
cd ~/ling-fast || exit 1
name=$1; bin=$2; shift 2
G=~/models/Ling-3.2-air-Maya-GGUF/Ling-3.2-air-Maya-L-IQ3_S-00001-of-00002.gguf
mkdir -p qset/$name
for f in $(ls $HOME/ling-fast/qset/ids/ids-*.txt | sort -V); do
  n=$(basename $f .txt | cut -d- -f2)
  ( cd engine && env "$@" LD_LIBRARY_PATH=/opt/rocm-7.2.4/lib:${LD_LIBRARY_PATH:-} $bin --gguf $G --max-context 32768 --kv fp16 --reserve-gb 12.4 \
      --profile data/expert-profile-ling32.bin --prompt-ids $f --n-predict 32 --temp 0 --spec-k 0 \
      ${QARGS:-} --dump-decode-logits ~/ling-fast/qset/$name/$n.bin > ~/ling-fast/qset/$name/$n.log 2>&1 )
  echo "$name $n rc=$? $(grep -E '^prompt:' qset/$name/$n.log | cut -c1-60)"
done
