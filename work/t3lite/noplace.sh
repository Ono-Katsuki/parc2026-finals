#!/bin/zsh
# 11/15 夜 持ち上げたのに置けない課題(軌跡つき通しから抽出)を追跡つきで直評価。置き場の見当と本当の差・最後の状態を見る
cd ~/dev/PARC2026_pre; L=work/t2eval/.mac_busy
until ( set -o noclobber; echo "noplace $$" > $L ) 2>/dev/null; do sleep 20; done
work/t3lite/tr.sh work/t3lite/noplace_gh.txt noplace_gh EVAL_EPS=2 TRACE4=10
work/t3lite/tru.sh work/t3lite/noplace_u40.txt noplace_u40 EVAL_EPS=2 TRACE4=10
rm -f $L; echo "$(date +%H:%M) NOPLACE_DONE"
