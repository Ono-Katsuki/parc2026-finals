#!/bin/zsh
# ★ 11/19 16:50 提出の形(聞き直しなし = T3_REQ=0)で s6 を 全重ね 60 / 素 60 で測る。今日の s6 の数字は聞き直しあり(qwen_req の symlink が残っていた)。印 NOREQ_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; B="--meta work/t3_train/BENCH.json"
until ( set -o noclobber; echo "noreq $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
P=(); for k in 0 1; do
  XENV="T3_CAMNET=1 T3_REQ=0" VIS_ONLY="" EXTRA="$B --cond-hard --cond-seed 951" $S/e2eqx.sh s6nr_3_$k work/t3sub_s6 work/t3sub/cs_$k work/t3_gtr_init_h 2 $((9001+k)) > $S/fxh/s6nr_3_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
echo "$(date +%H:%M) s6nr_3: $(grep -ah '合計' $S/fxh/s6nr_3_?.out | tr '\n' ' ')"; sleep 20
P=(); for k in 0 1; do
  XENV="T3_CAMNET=1 T3_REQ=0" VIS_ONLY="" EXTRA="$B" $S/e2eqx.sh s6nr_0_$k work/t3sub_s6 work/t3sub/cs_$k work/t3_gtr_init_h 2 $((9003+k)) > $S/fxh/s6nr_0_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
echo "$(date +%H:%M) s6nr_0: $(grep -ah '合計' $S/fxh/s6nr_0_?.out | tr '\n' ' ')"; echo NOREQ_DONE
