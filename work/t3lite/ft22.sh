#!/bin/zsh
# ★ 11/19 3:40 ft22v: 居間の視点つきの例を厚くして ft20v から追い学習。
#   根拠: 全重ね k6_3(視点の網は 59/60 合い)で 台所 15/26・居間 3/30・書斎 0/4。最初の置き点の誤差は居間で 中央 16cm(素は 0.3cm)、掴み点 3.9cm。
#   静止画(本当の行列、qview20.json)でも居間の置き点は 中央 19cm(12 枚中 10 枚が 8cm 超)。学習の居間は gt_view 276 + gt_view2 507 枚(全体の 6%、大半の課題が 3 枚)。
#   手順: 居間 42 課題を gt_view3 へ(見た目 4 × init 3 × 視点 6)→ ft20v から 1 周(忘れ止め 3500)→ 焼く → 学習外 177 枚の誤差 → 構成 s(r の Qwen 2 本を差し替え)を全重ね・素で。
#   比べる相手: 全重ね r_3(列 r1119b)・k6_3 18/60、素 gtrh k 77/73。印 FT22_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; PY=./venv/bin/python; B="--meta work/t3_train/BENCH.json"
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
until grep -q "R8_DONE" $S/resume_1119b.out 2>/dev/null; do sleep 30; done
until ( set -o noclobber; echo "ft22 $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
P=(); for k in 0 1 2; do PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw GV_ZMIN=0.3 GV_FILTER='LIVING_ROOM|STUDY' NVIS=4 GVSEED=L3 CAMGEN_TMP=/tmp/t3gtview3_$k $PY $S/gt_view.py $S/gt_view3 $k/3 3 6 > $S/gt_view3_$k.log 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
N=$(ls $S/gt_view3 | grep -c npz); echo "$(date +%H:%M) gt_view3 $N 枚"; [ $N -ge 1500 ] || { echo "★ 生成が少ない"; exit 1; }
caffeinate -i $PY $S/vlm_ft5.py Qwen/Qwen3.5-0.8B $S/ft22v_q08 --epochs 1 --lr 1e-4 --resume $S/ft20v_q08 --data $S/gt_view3 --replay $S/gt_view,$S/gt_view2,$S/gt_view_nz,$S/gt_pool,$S/gt_train,$S/gt_cover --replay-n 3500 > $S/ft22v_q08.log 2>&1 < /dev/null
grep -q FT_DONE $S/ft22v_q08.log || { echo "★ 学習失敗"; exit 1; }
$PY $S/bake_q.py $S/ft22v_q08 $PWD/$S/bake_ft22v 2>&1 | grep -a BAKE_DONE || { echo "★ 焼き込み失敗"; exit 1; }
echo "$(date +%H:%M) 誤差(ft22v 掴む・置く)"; QV_OUT=$S/qview_ft22.json MODEL=$PWD/$S/bake_ft22v MODELP=$PWD/$S/bake_ft22v $PY $S/qview.py $S/gt_view_ho 2>&1 | grep -a "n \|QVIEW\|Error"
rm -rf work/t3sub_s; cp -RP work/t3sub_r work/t3sub_s; ln -sfn $PWD/$S/bake_ft22v work/t3sub_s/model_weights/qwen; ln -sfn $PWD/$S/bake_ft22v work/t3sub_s/model_weights/qwen_place
run() {   # run <名前> <構成> <課題の分け方の前置き> <init> <全重ねなら 3> <ポート>
  P=(); for k in 0 1; do rm -f $PWD/$S/fxh/$1_$k.plog $PWD/$S/fxh/$1_$k.clog; X="T3_PLOG=$PWD/$S/fxh/$1_$k.plog T3_CAMLOG=$PWD/$S/fxh/$1_$k.clog"; E="$B"; [ "$5" = 3 ] && { X="T3_CAMNET=1 $X"; E="$B --cond-hard --cond-seed 951"; }
    XENV="$X" VIS_ONLY="" EXTRA="$E" $S/e2eqx.sh $1_$k $2 $3_$k $4 2 $(($6+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $S/fxh/$1_?.out | tr '\n' ' ')"; sleep 20 }
run s_3 work/t3sub_s work/t3sub/cs work/t3_gtr_init_h 3 8951
run s_0 work/t3sub_s work/t3sub/cs work/t3_gtr_init_h 0 8953
echo "$(date +%H:%M) FT22_DONE"
