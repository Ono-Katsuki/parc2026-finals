#!/bin/zsh
# 11/15 夜 取り出し元(皿・下の椀)や隣の物がいつ動くか: 追跡行に動いた量(TRACE_DISP)を出す
cd ~/dev/PARC2026_pre; L=work/t2eval/.mac_busy
until ( set -o noclobber; echo "dcol2 $$" > $L ) 2>/dev/null; do sleep 20; done
work/t3lite/tru.sh work/t3lite/dcol2.txt dcol2 EVAL_EPS=1 TRACE4=3 TRACE_DISP=1 TRACE_FCON=1
rm -f $L; echo "$(date +%H:%M) DCOL2_DONE"
