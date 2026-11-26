#!/bin/zsh
# ★ 11/18 20:45 p の gtrh が 70 vs k 77(p勝 4・k勝 11)。k は当て布なし・p は当て布ありで測ったので、k を当て布ありで取り直して対照にする(揺れの幅も出る)。印 R3_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
until ( set -o noclobber; echo "r1118c $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
P=(); for k in 0 1; do XENV="" VIS_ONLY="" EXTRA="--meta work/t3_train/BENCH.json" $S/e2eqx.sh k2_gh_$k work/t3sub_k work/t3sub/g17_gh_$k work/t3_gtr_init_h 2 $((8925+k)) > $S/fxh/k2_gh_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
echo "$(date +%H:%M) k2_gh: $(grep -ah '合計' $S/fxh/k2_gh_?.out | tr '\n' ' ')"; echo "$(date +%H:%M) R3_DONE"
