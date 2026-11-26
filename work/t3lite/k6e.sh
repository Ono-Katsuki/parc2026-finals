#!/bin/zsh
# ★ 11/19 19:55 種類の網 kind6(gt_view3 入り。gt_view_ho の机上では不採用だった)を通しで測る。根拠: 視点・ぼけで落ちる本は居間のマグ・ドレッシングの縁の型/高さの誤りで、
#   掴み方の値を摂動なしの回の値に差し替えると 視点 42→51・ぼけ 43→48。相手 = s6g_view 42・s6g_noise 43・s6nr_3 29・s6g_none 55。測定専用の写し work/t3sub_s6k(記録つき)。印 K6E_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; B="--meta work/t3_train/BENCH.json"
until ( set -o noclobber; echo "k6e $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
n=0; for m in view noise "" none; do t=${m:-all}; P=(); for k in 0 1; do
  XENV="T3_CAMNET=1 T3_REQ=0 T3_GLOG=$PWD/$S/fxh/s6k_${t}_$k.glog" VIS_ONLY="$m" EXTRA="$B --cond-hard --cond-seed 951" $S/e2eqx.sh s6k_${t}_$k work/t3sub_s6k work/t3sub/cs_$k work/t3_gtr_init_h 2 $((9031+n+k)) > $S/fxh/s6k_${t}_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) s6k_$t: $(grep -ah '合計' $S/fxh/s6k_${t}_?.out | tr '\n' ' ')"; n=$((n+2)); sleep 20; done
echo K6E_DONE
