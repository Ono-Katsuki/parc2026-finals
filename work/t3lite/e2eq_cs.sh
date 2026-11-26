#!/bin/zsh
# 11/16 朝 摂動の分解: 素で 2/2 の gtrh 30 課題(cs_0/cs_1、素 60/60)に、カメラだけ / 照明・背景だけ / ノイズだけ を掛けて通し。印 CS_DONE
cd ~/dev/PARC2026_pre || exit 1; L=work/t2eval/.mac_busy; S=work/t3lite
until ( set -o noclobber; echo "e2eqcs $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
for o in view bg noise; do P=()
  for k in 0 1; do VIS_ONLY=$o EXTRA="--meta work/t3_train/BENCH.json --cond-hard --cond-seed 951" $S/e2eqx.sh cs_${o}_$k work/t3sub_g work/t3sub/cs_$k work/t3_gtr_init_h 2 $((8795+k)) > $S/fxh/cs_${o}_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done; sleep 20
  echo "$(date +%H:%M) $o: $(grep -ah '合計' $S/fxh/cs_${o}_?.out | tr '\n' ' ')"
done
echo "$(date +%H:%M) CS_DONE"
