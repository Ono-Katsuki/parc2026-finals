#!/bin/zsh
# ★ 11/19 9:40 ft23k: 什器の点を答える Qwen(qwen_fx = ft17k)を、視点・見た目・ノイズつきの什器の例で追い学習。
#   根拠: 什器 24 本は素 17 → 全重ね 2(r_fx3・p5_fx3・qx_fx3 とも)。ft17k の学習は素の絵(gt_fx 660 + gt_fx2 1430)だけ。gt_fx_v 1,760 枚(11/19 0 時、什器の網用)は Qwen に未使用。
#   手順: gt_fx_v2(別の種・init 40〜)と 学習外 gt_fx_vho(init 0〜3 = 通しの評価と同じ)を作る → ft17k の誤差(基準)→ ft23k → 誤差 → 構成 u(s + qwen_fx2)を什器 素・全重ねで。相手 r_fx 17・r_fx3 2。印 FT23_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; B="--meta work/t3_train/BENCH.json"
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1

until grep -q R9_DONE $S/resume_1119c.out 2>/dev/null; do sleep 30; done
until ( set -o noclobber; echo "ft23 $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
run() {   # run <名前> <構成> <課題の分け方の前置き> <init> <全重ねなら 3> <ポート>
  P=(); for k in 0 1; do rm -f $PWD/$S/fxh/$1_$k.plog $PWD/$S/fxh/$1_$k.clog; X="T3_PLOG=$PWD/$S/fxh/$1_$k.plog T3_CAMLOG=$PWD/$S/fxh/$1_$k.clog"; E="$B"; [ "$5" = 3 ] && { X="T3_CAMNET=1 $X"; E="$B --cond-hard --cond-seed 951"; }
    XENV="$X" VIS_ONLY="" EXTRA="$E" $S/e2eqx.sh $1_$k $2 $3_$k $4 2 $(($6+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $S/fxh/$1_?.out | tr '\n' ' ')"; sleep 20 }
PY=./venv/bin/python; G="PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw"
P=(); for k in 0 1 2; do env ${=G} GVSEED=B GV_EP0=40 CAMGEN_TMP=/tmp/t3gtfxv2_$k $PY $S/gt_fx_v.py $S/gt_fx_v2 $k/3 > $S/gt_fx_v2_$k.log 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
env ${=G} GVSEED=H GV_EP0=0 NVIS=3 CAMGEN_TMP=/tmp/t3gtfxvh $PY $S/gt_fx_v.py $S/gt_fx_vho 0/1 4 3 > $S/gt_fx_vho.log 2>&1 < /dev/null
N=$(ls $S/gt_fx_v2 | grep -c npz); H=$(ls $S/gt_fx_vho | grep -c npz); echo "$(date +%H:%M) gt_fx_v2 $N 枚・gt_fx_vho $H 枚"; [ $N -ge 1000 -a $H -ge 100 ] || { echo "★ 生成が少ない"; exit 1; }
echo "$(date +%H:%M) 基準 ft17k"; $PY $S/fx_qeval.py $S/ft17k_q08 --gt $S/gt_fx_vho --out $S/fxq_ft17k_vho.json 2>&1 | grep -av "fast path\|^$" | tail -12
caffeinate -i $PY $S/vlm_ft5.py Qwen/Qwen3.5-0.8B $S/ft23k_q08 --epochs 1 --lr 5e-5 --resume $S/ft17k_q08 --data $S/gt_fx_v,$S/gt_fx_v2 --replay $S/gt_fx,$S/gt_fx2,$S/gt_cover,$S/gt_cad,$S/gt_off,$S/gt_pool --replay-n 1500 > $S/ft23k_q08.log 2>&1 < /dev/null
grep -q FT_DONE $S/ft23k_q08.log || { echo "★ 学習失敗"; exit 1; }
echo "$(date +%H:%M) ft23k 学習外"; $PY $S/fx_qeval.py $S/ft23k_q08 --gt $S/gt_fx_vho --out $S/fxq_ft23k_vho.json 2>&1 | grep -av "fast path\|^$" | tail -12
echo "$(date +%H:%M) ft23k 素"; $PY $S/fx_qeval.py $S/ft23k_q08 --gt $S/gt_fx_r --out $S/fxq_ft23k_r.json 2>&1 | grep -av "fast path\|^$" | tail -6
$PY $S/bake_q.py $S/ft23k_q08 $PWD/$S/bake_ft23k 2>&1 | grep -a BAKE_DONE || { echo "★ 焼き込み失敗"; exit 1; }
ln -sfn $PWD/$S/bake_ft23k work/t3sub_u/model_weights/qwen_fx2
run u_fx work/t3sub_u work/t3sub/g17_fx work/t3_fx_init 0 8963
run u_fx3 work/t3sub_u work/t3sub/g17_fx work/t3_fx_init 3 8965
echo "$(date +%H:%M) FT23_DONE"
