#!/bin/zsh
# 列の記録(rq28 の .out)に「合計」の行が n 本そろうか RQ27_DONE が出るまで待つ(11/23・見張り用。何も変えない)。
#   usage: wait_sets.sh <列の .out> <合計の行の本数> [上限の分(既定 50)]
f=$1; n=$2; m=${3:-50}; i=0
while [ $i -lt $((m * 4)) ]; do
  c=$(grep -c '合計' $f 2>/dev/null); [ -z "$c" ] && c=0
  [ $c -ge $n ] && break
  grep -q 'RQ27_DONE' $f 2>/dev/null && break
  /bin/sleep 15; i=$((i + 1))
done
date +%H:%M; tail -4 $f
