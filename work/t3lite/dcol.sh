#!/bin/zsh
# 11/15 夜 終了したのに衝突扱いの u40 課題: 何がどれだけ動いたか(json の moved)と終了状態を見る
cd ~/dev/PARC2026_pre; L=work/t2eval/.mac_busy
until ( set -o noclobber; echo "dcol $$" > $L ) 2>/dev/null; do sleep 20; done
work/t3lite/tru.sh work/t3lite/dcol.txt dcol EVAL_EPS=3 FXEND=1
rm -f $L; echo "$(date +%H:%M) DCOL_DONE"
