#!/bin/zsh
# ★ 11/20 「終わり」の手本の収集のやり直し(置けない配置で落ちた 1 つ運ぶ課題の残り。済んだ試行は飛ばす)→ 件数を数える。印 DONECH3_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy
until ( set -o noclobber; echo "done_chain3 $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
for k in 0 1 2; do ( $S/done_col.sh dc_tr$k work/t3_train work/none $S/done_train.txt $k/3 EVAL_LO=2000 EVAL_EPS=1 XDUMP=$S/done_d/dc_tr ) & done; wait
for d in dc_off dc_3 dc_tr dc_tr0 dc_tr1; do echo "$d $(ls $S/done_d/$d 2>/dev/null | wc -l)"; done; echo "$(date +%H:%M) DONECH3_DONE"
