#!/bin/zsh
# ★ 11/18 「寄れず」の正体: k と同じ構成(測定用 kl)で、Qwen+向きの網が出した狙いの点を 1 話ごとに残し、本当の物の位置と突き合わせる。全重ね(種 951)と視点。印 PL_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
until ( set -o noclobber; echo "pl $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
run() { P=(); for k in 0 1; do rm -f $PWD/$S/fxh/$1_$k.plog; XENV="T3_CAMNET=1 T3_PLOG=$PWD/$S/fxh/$1_$k.plog" VIS_ONLY="$6" EXTRA="$5" $S/e2eqx.sh $1_$k work/t3sub_kl work/t3sub/$2_$k $3 2 $(($4+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $S/fxh/$1_?.out | tr '\n' ' ')"; sleep 20; }
B="--meta work/t3_train/BENCH.json"; C="$B --cond-hard --cond-seed 951"; H=work/t3_gtr_init_h
run pl_3 cs $H 8911 "$C" ""; run pl_v cs $H 8913 "$C" view; run pl_b cs $H 8915 "$C" bg
echo "$(date +%H:%M) PL_DONE"
