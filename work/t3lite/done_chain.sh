#!/bin/zsh
# ★ 11/19 「終わり」の手本の収集の列(nxt1119 の後)。3 本並走。印 DONECH_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; F=/Users/USER/dev/PARC2026_final/compe/t3/assets
until ( set -o noclobber; echo "done_chain $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
( $S/done_col.sh dc_off $F/bddl_files/libero_t3 $F/init_files/libero_t3 $S/two1.txt 0/1 EVAL_LO=10 EVAL_EPS=40 ) &
( $S/done_col.sh dc_3 $S/two_bddl work/none $S/two3.txt 0/1 EVAL_LO=2000 EVAL_EPS=10; $S/done_col.sh dc_tr0 work/t3_train work/none $S/done_train.txt 0/2 EVAL_LO=2000 EVAL_EPS=1 ) &
( $S/done_col.sh dc_tr1 work/t3_train work/none $S/done_train.txt 1/2 EVAL_LO=2000 EVAL_EPS=1 ) &
wait; for n in dc_off dc_3 dc_tr0 dc_tr1; do grep -aq "EVAL_DONE" $S/fxh/$n.log || echo "★ 失敗 $n"; done; echo "$(date +%H:%M) DONECH_DONE"
