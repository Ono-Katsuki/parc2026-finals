#!/bin/zsh
# ★ 11/19 提出 zip の写し元(work/t3sub_s6z)を 環境変数なし で回し、s6k_none(T3_CAMNET=1 T3_REQ=0 つき)と本ごとに一致するか確かめる。印 S6Z_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; B="--meta work/t3_train/BENCH.json"
until ( set -o noclobber; echo "s6z_chk $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
P=(); for k in 0 1; do XENV="" VIS_ONLY=none EXTRA="$B --cond-hard --cond-seed 951" $S/e2eqx.sh s6z_none_$k work/t3sub_s6z work/t3sub/cs_$k work/t3_gtr_init_h 2 $((9041+k)) > $S/fxh/s6z_none_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
echo "$(date +%H:%M) s6z_none: $(grep -ah '合計' $S/fxh/s6z_none_?.out | tr '\n' ' ')"; echo S6Z_DONE
