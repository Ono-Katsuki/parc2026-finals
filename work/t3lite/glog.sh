#!/bin/zsh
# ★ 11/19 18:05 視点だけで落ちる本は点が合っている(見当 1cm・手首の補正後 0.4〜0.8cm)のに掴めない → 最初の正面の絵から決まる掴み方(種類の網の高さ・縁の寸法・柄の型、向きの網の yaw)が
#   素と視点つきで同じ本についてどう変わるかを記録して比べる。t3sub_s6l(測定専用)+ T3_GLOG。印 GLOG_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; B="--meta work/t3_train/BENCH.json"
until ( set -o noclobber; echo "glog $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
n=0; for m in none view noise; do P=(); for k in 0 1; do
  XENV="T3_CAMNET=1 T3_REQ=0 T3_GLOG=$PWD/$S/fxh/s6g_${m}_$k.glog" VIS_ONLY=$m EXTRA="$B --cond-hard --cond-seed 951" $S/e2eqx.sh s6g_${m}_$k work/t3sub_s6l work/t3sub/cs_$k work/t3_gtr_init_h 2 $((9011+n+k)) > $S/fxh/s6g_${m}_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) s6g_$m: $(grep -ah '合計' $S/fxh/s6g_${m}_?.out | tr '\n' ' ')"; n=$((n+2)); sleep 20; done
echo GLOG_DONE
