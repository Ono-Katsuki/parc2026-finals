#!/bin/zsh
# 11/16 視点だけの摂動 + 本当のカメラ行列(測定専用): 逆投影を直せばどこまで戻るかの上限。印 CSO_DONE
cd ~/dev/PARC2026_pre || exit 1; L=work/t2eval/.mac_busy; S=work/t3lite
until ( set -o noclobber; echo "e2eqcso $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
P=()
for k in 0 1; do F=$HOME/dev/PARC2026_pre/$S/fxh/camf_$k.json
  PARC_CAM_FILE=$F XENV="T3_CAMF=$F" VIS_ONLY=view EXTRA="--meta work/t3_train/BENCH.json --cond-hard --cond-seed 951" $S/e2eqx.sh cso_view_$k work/t3sub_g work/t3sub/cs_$k work/t3_gtr_init_h 2 $((8795+k)) > $S/fxh/cso_view_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
echo "$(date +%H:%M) view+本当のカメラ: $(grep -ah '合計' $S/fxh/cso_view_?.out | tr '\n' ' ')"
echo "$(date +%H:%M) CSO_DONE"
