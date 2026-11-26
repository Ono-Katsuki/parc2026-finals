#!/bin/zsh
# ★ 11/16 視点だけの摂動で、視点を当てる網(T3_CAMNET=1)あり: (a) 今の Qwen (b) 掴む側を ft19v(摂動つきで追い学習)に。素で 60/60 の gtrh 30 課題(今は 8/60、本当の行列で 9/60)。出力 work/t3lite/e2eq_cv.out、印 CV_DONE
cd ~/dev/PARC2026_pre || exit 1; L=work/t2eval/.mac_busy; S=work/t3lite; G=$PWD/work/t3sub_g; H=work/t3sub_h
while ps -axo command | grep -q "[q]view19.sh\|[g]tview.sh"; do sleep 30; done
until ( set -o noclobber; echo "e2eqcv $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
run() {  # 名前 提出の置き場
  P=(); for k in 0 1; do XENV="T3_CAMNET=1" VIS_ONLY=view EXTRA="--meta work/t3_train/BENCH.json --cond-hard --cond-seed 951" $S/e2eqx.sh $1_$k $2 work/t3sub/cs_$k work/t3_gtr_init_h 2 $((8795+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $S/fxh/$1_?.out | tr '\n' ' ')"
}
run cv_a work/t3sub_g
if [ -f $S/bake_ft19v/model.safetensors ]; then
  mkdir -p $H/model_weights; cp $G/policy_server.py $G/requirements.txt $H/; for f in $G/model_weights/*; do n=${f:t}; [ $n = qwen ] || ln -sfn $f $H/model_weights/$n; done; ln -sfn $PWD/$S/bake_ft19v $H/model_weights/qwen
  run cv_b $H
fi
echo "$(date +%H:%M) CV_DONE"
