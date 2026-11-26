#!/bin/bash
# 3 本目のレグ(d)の学習が終わったら(物差しと並走で)同じデータの 2 周のレグ(e)を起動。印 out/wait_e.log
cd /workspace/p7 || exit 1
until grep -q "FT_DONE\|Error\|Traceback\|★" out/run7_d.log; do sleep 20; done
grep -q "FT_DONE" out/run7_d.log || { echo "★ d が失敗"; exit 1; }
date -u +%H:%M; nohup bash pod7/run7d.sh e > out/run7_e.log 2>&1 < /dev/null &
echo "E_STARTED"
