#!/bin/zsh
# ★ 11/17 新構成(視点の網 + ft20v + dref9v = t3sub_i)を採用の物差しで: gtrh 132(基準 g17 74)・u40 80(基準 27)、素。cs の 30 課題は今の形で 60/60 のものを選んだので他の構成は必ず下に見える(選抜の偏り)→ 選抜していない物差しで判定。印 D9E_DONE
cd ~/dev/PARC2026_pre || exit 1; ST=work/t3lite; L=work/t2eval/.mac_busy; I=work/t3sub_i
until ( set -o noclobber; echo "d9e $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
run() { P=(); for k in 0 1; do XENV="T3_CAMNET=1" VIS_ONLY="" EXTRA="--meta work/t3_train/BENCH.json" $ST/e2eqx.sh $1_$k $I work/t3sub/$2_$k $3 2 $(($4+k)) > $ST/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $ST/fxh/$1_?.out | tr '\n' ' ')"; }
run d9_gh g17_gh work/t3_gtr_init_h 8851; run d9_u40 g17_u40 work/t3_u55_init 8853
echo "$(date +%H:%M) D9E_DONE"
