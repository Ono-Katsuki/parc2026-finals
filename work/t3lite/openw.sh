#!/bin/zsh
# 11/16 未明 指の開きの上限(片指 3cm = 全開 4cm の 3/4)で、支え・隣の物を動かす本が減るか。基準は dcol3u / dcol3g(同じ頭・同じ補正器)。印 OPENW_DONE
cd ~/dev/PARC2026_pre; L=work/t2eval/.mac_busy
until ( set -o noclobber; echo "openw $$" > $L ) 2>/dev/null; do sleep 20; done
work/t3lite/tru.sh work/t3lite/u40_all.txt opw3u EVAL_EPS=2 OPENW=.03
work/t3lite/tr.sh work/t3lite/gh_all.txt opw3g EVAL_EPS=2 OPENW=.03
rm -f $L; echo "$(date +%H:%M) OPENW_DONE"
