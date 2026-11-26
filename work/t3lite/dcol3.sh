#!/bin/zsh
# 11/16 未明 LB は終了本の大半が衝突扱い → u40 と gtrh の全課題で「何が・いつ 1mm を超えて動いたか」を追跡行(TRACE_DISP)で取る。印 DCOL3_DONE
cd ~/dev/PARC2026_pre; L=work/t2eval/.mac_busy
until ( set -o noclobber; echo "dcol3 $$" > $L ) 2>/dev/null; do sleep 20; done
work/t3lite/tru.sh work/t3lite/u40_all.txt dcol3u EVAL_EPS=2 TRACE4=3 TRACE_DISP=1 TRACE_FCON=1
work/t3lite/tr.sh work/t3lite/gh_all.txt dcol3g EVAL_EPS=2 TRACE4=3 TRACE_DISP=1 TRACE_FCON=1
rm -f $L; echo "$(date +%H:%M) DCOL3_DONE"
