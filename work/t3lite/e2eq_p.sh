#!/bin/zsh
# ★ 11/18 物の名前の分岐(掴む高さ・本/モカの向き・柄の型・縁の寸法)を学習した網 kind3 に置き換えた t3sub_p を、素の u40 80・gtrh 132 で k と対に比べる。印 P_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
until grep -q CL_DONE $S/e2eq_cl.out 2>/dev/null; do sleep 30; done
until ( set -o noclobber; echo "p $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
run() { P=(); for k in 0 1; do XENV="" VIS_ONLY="$6" EXTRA="$5" $S/e2eqx.sh $1_$k work/t3sub_p work/t3sub/$2_$k $3 2 $(($4+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $S/fxh/$1_?.out | tr '\n' ' ')"; sleep 20; }
B="--meta work/t3_train/BENCH.json"
run p_u40 g17_u40 work/t3_u55_init 8921 "$B" ""; run p_gh g17_gh work/t3_gtr_init_h 8923 "$B" ""
echo "$(date +%H:%M) P_DONE"
