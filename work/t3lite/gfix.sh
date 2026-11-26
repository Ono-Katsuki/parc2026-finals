#!/bin/zsh
# ★ 11/19 19:00 上限の測定: 視点だけ・ぼけだけの回で、掴み方の値(種類の網の 7 値・手首の向き)を 摂動なしの回(s6g_none)の同じ本の値に差し替える。点(pk/pl)は差し替えない。
#   相手は s6g_view 42・s6g_noise 43(素 55)。戻る本数 = 掴み方を直したときの上限。測定専用(work/t3sub_s6l)。印 GFIX_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; B="--meta work/t3_train/BENCH.json"
until ( set -o noclobber; echo "gfix $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
n=0; for m in view noise; do P=(); for k in 0 1; do
  XENV="T3_CAMNET=1 T3_REQ=0 T3_GFIX=$PWD/$S/fxh/s6g_none_$k.glog T3_GLOG=$PWD/$S/fxh/s6x_${m}_$k.glog" VIS_ONLY=$m EXTRA="$B --cond-hard --cond-seed 951" $S/e2eqx.sh s6x_${m}_$k work/t3sub_s6l work/t3sub/cs_$k work/t3_gtr_init_h 2 $((9021+n+k)) > $S/fxh/s6x_${m}_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) s6x_$m: $(grep -ah '合計' $S/fxh/s6x_${m}_?.out | tr '\n' ' ')"; n=$((n+2)); sleep 20; done
echo GFIX_DONE
