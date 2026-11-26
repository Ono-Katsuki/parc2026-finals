#!/bin/zsh
# ★ 11/18 ft21v の残り 2 条件(素 gtrh・視点)。相手 k: 77・35。印 N2_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; N=work/t3sub_n
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
until ( set -o noclobber; echo "n2 $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
run() { P=(); for k in 0 1; do XENV="T3_CAMNET=1" VIS_ONLY="$6" EXTRA="$5" $S/e2eqx.sh $1_$k $N work/t3sub/$2_$k $3 2 $(($4+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $S/fxh/$1_?.out | tr '\n' ' ')"; sleep 20; }
B="--meta work/t3_train/BENCH.json"; C="$B --cond-hard --cond-seed 951"; H=work/t3_gtr_init_h
run n_gh g17_gh $H 8897 "$B" ""; run n_v cs $H 8899 "$C" view
echo "$(date +%H:%M) N2_DONE"
