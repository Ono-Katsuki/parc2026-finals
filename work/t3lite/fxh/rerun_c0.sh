#!/bin/zsh
# ★ 11/22 c951 シャード 0 の 2 本(椀 → 棚の上 ep1・赤マグ → 左の皿 ep1)が、zip を作りながら走らせた回だけ速く終わった(217 → 164・176 → 143)。静かな状態で走らせ直して、負荷で変わるのか読み手で変わるのかを分ける。
cd ~/dev/PARC2026_pre || exit 1; F=work/t3lite/fxh
until grep -aq 'RQ27_DONE\|★' $F/rq27g.out; do sleep 60; done
mkdir -p $F/c0_busy_1122; for f in $F/rq_kzs15fdcg_c951_0.*; do mv "$f" $F/c0_busy_1122/; done
work/t3lite/rq27.sh "kzs15fdcg:c951:0" > $F/rq27h.out 2>&1 < /dev/null
echo RERUN_C0_DONE >> $F/rq27h.out
