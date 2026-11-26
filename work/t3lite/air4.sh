#!/bin/zsh
# 11/15 真上で空振りする 4 課題(スープ・トマト・バター・ワイン)を追跡つきで直評価。高さの見当と本当の差を見る
cd ~/dev/PARC2026_pre; L=work/t2eval/.mac_busy
until ( set -o noclobber; echo "air4 $$" > $L ) 2>/dev/null; do sleep 20; done
work/t3lite/tr.sh work/t3lite/air4.txt air4 EVAL_EPS=1 TRACE4=5
rm -f $L
