#!/bin/zsh
# ★ 11/16 視点だけの摂動: (c) 視点の網 + 掴む・置くとも ft19v (d) さらに遠目の補正器の直しを捨てる(T3_NOFAR、測定専用)。比べる相手 cv_b 10/60(掴む側だけ ft19v)。出力 work/t3lite/e2eq_cw.out、印 CW_DONE
cd ~/dev/PARC2026_pre || exit 1; L=work/t2eval/.mac_busy; S=work/t3lite; G=$PWD/work/t3sub_g; H=work/t3sub_h
until ( set -o noclobber; echo "e2eqcw $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
cp $G/policy_server.py $H/; ln -sfn $PWD/$S/bake_ft19v $H/model_weights/qwen_place
run() {  # 名前 サーバの環境 ポートの頭
  P=(); for k in 0 1; do XENV="$2" VIS_ONLY=view EXTRA="--meta work/t3_train/BENCH.json --cond-hard --cond-seed 951" $S/e2eqx.sh $1_$k $H work/t3sub/cs_$k work/t3_gtr_init_h 2 $(($3+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $S/fxh/$1_?.out | tr '\n' ' ')"
}
run cw_c "T3_CAMNET=1" 8801; run cw_d "T3_CAMNET=1 T3_NOFAR=1" 8803
echo "$(date +%H:%M) CW_DONE"
