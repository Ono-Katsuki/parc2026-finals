#!/bin/zsh
# ★ 11/19 11:50 ft23 のあと: s6 の全重ね 60 本を 種類の網の記録(T3_KLOG = 掴む点つき)で回し直す。
#   目的 (1) マグ 3 個の場面(素 14/14 → 全重ね 2/14・寄るが持ち上がらない)で掴む点がどれだけずれているか (2) s6_3 29/60 の再現の幅。印 MUG_DONE
#   記録の名前 s6b_3_{0,1}.klog は新しい名前(追記される。回し直すときは名前を変える)
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; B="--meta work/t3_train/BENCH.json"
until grep -q "FT23_DONE\|★" $S/ft23.out 2>/dev/null; do sleep 30; done
until ( set -o noclobber; echo "mug $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
P=(); for k in 0 1; do
  XENV="T3_CAMNET=1 T3_KLOG=$PWD/$S/fxh/s6b_3_$k.klog" VIS_ONLY="" EXTRA="$B --cond-hard --cond-seed 951" $S/e2eqx.sh s6b_3_$k work/t3sub_s6 work/t3sub/cs_$k work/t3_gtr_init_h 2 $((8967+k)) > $S/fxh/s6b_3_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
echo "$(date +%H:%M) s6b_3: $(grep -ah '合計' $S/fxh/s6b_3_?.out | tr '\n' ' ')"; echo MUG_DONE
