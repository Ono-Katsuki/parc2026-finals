#!/bin/zsh
# 11/15 空振りの 3 課題(バター・クリームチーズ・スープ)で、降下が止まる時に指が何に触れているかを見る(測定専用)
cd ~/dev/PARC2026_pre; L=work/t2eval/.mac_busy
until ( set -o noclobber; echo "air3 $$" > $L ) 2>/dev/null; do sleep 20; done
work/t3lite/tr.sh work/t3lite/air3.txt air3 EVAL_EPS=1 TRACE4=5 TRACE_FCON=1
rm -f $L
