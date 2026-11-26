#!/bin/zsh
# ★ 11/16 夜 ft20v: 掴む・置くを 1 本で(ft19v は置く点も ft19p と同じ精度だった)。ft13k から、摂動つき gt_view + gt_view2 + 素の忘れ止め 3000(ft19v は 1200 で素の通しが 60 → 56)
#   → 焼く → 学習外 177 枚の誤差 → 通し: 素(視点の網なし)r と 視点だけ(視点の網あり)v。比べる相手: 素 56/60(ft19v)・60/60(今)、視点 15/60(ft19v)。出力 ft20.out、印 FT20_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; PY=./venv/bin/python; H=work/t3sub_h
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
while ps -axo command | grep -q "[g]tview2.sh"; do sleep 30; done
grep -q GTVIEW2_DONE $S/gtview2.out || { echo "生成が終わっていない"; exit 1; }
until ( set -o noclobber; echo "ft20 $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
caffeinate -i $PY $S/vlm_ft5.py Qwen/Qwen3.5-0.8B $S/ft20v_q08 --epochs 1 --lr 1e-4 --resume $S/ft13k_q08 --data $S/gt_view,$S/gt_view2 --replay $S/gt_pool,$S/gt_train,$S/gt_t3d,$S/gt_cover,$S/gt_cad,$S/gt_off --replay-n 3000 > $S/ft20v_q08.log 2>&1 < /dev/null
grep -q FT_DONE $S/ft20v_q08.log || { echo "学習失敗"; exit 1; }
$PY $S/bake_q.py $S/ft20v_q08 $PWD/$S/bake_ft20v 2>&1 | grep -a BAKE_DONE || { echo "焼き込み失敗"; exit 1; }
echo "$(date +%H:%M) 誤差(ft20v 掴む・置く)"; QV_OUT=$S/qview_ft20.json MODEL=$PWD/$S/bake_ft20v MODELP=$PWD/$S/bake_ft20v $PY $S/qview.py $S/gt_view_ho 2>&1 | grep -a "n \|QVIEW\|Error"
cp work/t3sub_g/policy_server.py $H/; ln -sfn $PWD/$S/bake_ft20v $H/model_weights/qwen; ln -sfn $PWD/$S/bake_ft20v $H/model_weights/qwen_place
run() { P=(); for k in 0 1; do XENV="$2" VIS_ONLY="$4" EXTRA="$5" $S/e2eqx.sh $1_$k $H work/t3sub/cs_$k work/t3_gtr_init_h 2 $(($3+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $S/fxh/$1_?.out | tr '\n' ' ')"; }
run f20_r "" 8813 "" ""; run f20_v "T3_CAMNET=1" 8815 view "--meta work/t3_train/BENCH.json --cond-hard --cond-seed 951"
echo "$(date +%H:%M) FT20_DONE"
