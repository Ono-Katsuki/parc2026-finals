#!/bin/zsh
# 11/15 夜 椀を置いたのに done にならない課題を、終了時の位置・触れている物つき(FXEND)で直評価
cd ~/dev/PARC2026_pre; L=work/t2eval/.mac_busy
until ( set -o noclobber; echo "npb $$" > $L ) 2>/dev/null; do sleep 20; done
work/t3lite/tr.sh work/t3lite/npb_gh.txt npb_gh EVAL_EPS=2 FXEND=1
work/t3lite/tru.sh work/t3lite/npb_u40.txt npb_u40 EVAL_EPS=2 FXEND=1
rm -f $L; echo "$(date +%H:%M) NPB_DONE"
