#!/bin/zsh
# ★ 11/20 提出 zip の写し元(work/t3sub_s6dz)を 環境変数なし で公式 4 課題 × init 10 を回し、s6d_off(39/40)と本ごとに一致するか確かめる。印 S6DZ_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; F=$HOME/dev/PARC2026_final/compe/t3/assets
until ( set -o noclobber; echo "s6dz_chk $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
P=(); for k in 0 1; do XENV="" VIS_ONLY="" EXTRA="" $S/e2eqx.sh s6dz_off_$k work/t3sub_s6dz work/t3sub/offb_$k $F/init_files/libero_t3 10 $((9081+k)) > $S/fxh/s6dz_off_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
echo "$(date +%H:%M) s6dz_off: $(grep -ah '合計' $S/fxh/s6dz_off_?.out | tr '\n' ' ')"; echo S6DZ_DONE
