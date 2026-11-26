#!/bin/zsh
# ★ 11/20 11:00 ft23b で掴む点は合った(cs60 全重ね 6cm 超 3/60)のに成功は 32 のまま → 残りはどこか。測定専用の写し work/t3sub_s6k_ft23b(s6k の Qwen だけ bake_ft23b)。
#   cs60 全重ね 種 951 で (g) 掴み方の値だけ摂動なしの回の値に(T3_GFIX)(p) 最初の点だけ摂動なしの回の値に(T3_PFIX)。相手: qft23b_c951 32・両方差し替え s6kp_all 44・摂動なし 56。
#   g が 44 に近ければ掴み方の網(kind6・向き)を全重ねの画で学習し直す。p が近ければ置く点。どちらも 32 付近なら 2 つが両方要る。  印 GFB_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; B="--meta work/t3_train/BENCH.json"; D=work/t3sub_s6k_ft23b; G=$PWD/$S/fxh/s6k_none
until ( set -o noclobber; echo "gfb $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
run() {   # run <名前> <フック名> <ポート>
  P=(); for k in 0 1; do XENV="T3_CAMNET=1 T3_REQ=0 $2=${G}_$k.glog" VIS_ONLY="" EXTRA="$B --cond-hard --cond-seed 951" $S/e2eqx.sh $1_$k $D work/t3sub/cs_$k work/t3_gtr_init_h 2 $(($3+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $S/fxh/$1_?.out | tr '\n' ' ')"; sleep 20 }
run s6kbg_c951 T3_GFIX 9131
run s6kbp_c951 T3_PFIX 9133
echo GFB_DONE
