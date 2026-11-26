#!/bin/zsh
# 11/16 朝 提出の形(t3sub_g)を摂動 3 重ね(照明/背景+カメラ+ノイズ、--cond-hard 種 951)で通し: gtrh → u40。素の tjd と対で比べる。印 CND_DONE
cd ~/dev/PARC2026_pre || exit 1; L=work/t2eval/.mac_busy; S=work/t3lite
until ( set -o noclobber; echo "e2eqcnd $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
for st in "gh work/t3_gtr_init_h" "u40 work/t3_u55_init"; do a=(${=st}); P=()
  for k in 0 1; do EXTRA="--meta work/t3_train/BENCH.json --cond-hard --cond-seed 951" $S/e2eqx.sh cnd_${a[1]}_$k work/t3sub_g work/t3sub/g17_${a[1]}_$k ${a[2]} 2 $((8795+k)) > $S/fxh/cnd_${a[1]}_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done; sleep 20
  echo "$(date +%H:%M) ${a[1]}: $(grep -ah '合計' $S/fxh/cnd_${a[1]}_?.out | tr '\n' ' ')"
done
echo "$(date +%H:%M) CND_DONE"
