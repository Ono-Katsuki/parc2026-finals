#!/bin/zsh
# ★ 11/19 14:25 ユーザーの指示: s6 の全重ね 60 本を動画つきで回し直す(条件は s6_3 と同じ = 課題順・種 951)。
#   見るもの: マグ 3 個の場面(点は 1cm なのに持ち上がらない)・フライパン・椀。動画は work/t3lite/vid_s6_3/。印 VID_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; B="--meta work/t3_train/BENCH.json"
until grep -q "NOFAR_DONE" $S/nofar.out 2>/dev/null; do sleep 30; done
until ( set -o noclobber; echo "vid $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
P=(); for k in 0 1; do
  XENV="T3_CAMNET=1" VIS_ONLY="" EXTRA="$B --cond-hard --cond-seed 951 --video-dir $S/vid_s6_3" $S/e2eqx.sh s6v_3_$k work/t3sub_s6 work/t3sub/cs_$k work/t3_gtr_init_h 2 $((8985+k)) > $S/fxh/s6v_3_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
echo "$(date +%H:%M) s6v_3: $(grep -ah '合計' $S/fxh/s6v_3_?.out | tr '\n' ' ')"; echo VID_DONE
