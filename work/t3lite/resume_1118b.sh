#!/bin/zsh
# ★ 11/18 19:30 ミーティング明け。(1) 当て布(work/macfix.py)入りで k の全重ね(種 951)を測り直す(前は cl_3 = 17/60 相当、黒い画の回が約 1 割) (2) 名前分岐なし p の gtrh 取り直し。印 R2_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
until ( set -o noclobber; echo "r1118b $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
B="--meta work/t3_train/BENCH.json"; H=work/t3_gtr_init_h
P=(); for k in 0 1; do rm -f $PWD/$S/fxh/clf_3_$k.plog $PWD/$S/fxh/clf_3_$k.clog; XENV="T3_CAMNET=1 T3_PLOG=$PWD/$S/fxh/clf_3_$k.plog T3_CAMLOG=$PWD/$S/fxh/clf_3_$k.clog" VIS_ONLY="" EXTRA="$B --cond-hard --cond-seed 951" $S/e2eqx.sh clf_3_$k work/t3sub_kl work/t3sub/cs_$k $H 2 $((8917+k)) > $S/fxh/clf_3_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
echo "$(date +%H:%M) clf_3: $(grep -ah '合計' $S/fxh/clf_3_?.out | tr '\n' ' ')"; sleep 20
P=(); for k in 0 1; do XENV="" VIS_ONLY="" EXTRA="$B" $S/e2eqx.sh p_gh_$k work/t3sub_p work/t3sub/g17_gh_$k $H 2 $((8923+k)) > $S/fxh/p_gh_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
echo "$(date +%H:%M) p_gh: $(grep -ah '合計' $S/fxh/p_gh_?.out | tr '\n' ' ')"; echo "$(date +%H:%M) R2_DONE"
