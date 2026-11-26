#!/bin/zsh
# ★ 11/18 ft21v: ft20v にノイズつきの写し(gt_view_nz)を足して続ける。忘れ止め = 摂動つき gt_view・gt_view2 と素のプール 計 3000
#   → 焼く → 学習外 177 枚の誤差(相手 ft20v: ノイズあり 掴む 2.5cm・57%、全部 0.9cm・77%)→ 通し: ノイズ・全重ね・素 u40(相手 k: 46・17・24)。印 FT21_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; PY=./venv/bin/python; N=work/t3sub_n
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus $PY $S/gt_nz.py $S/gt_view_nz $S/gt_view,$S/gt_view2 3 | tail -1 | grep GTNZ_DONE || { echo "写し失敗"; exit 1; }
until ( set -o noclobber; echo "ft21 $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
caffeinate -i $PY $S/vlm_ft5.py Qwen/Qwen3.5-0.8B $S/ft21v_q08 --epochs 1 --lr 1e-4 --resume $S/ft20v_q08 --data $S/gt_view_nz --replay $S/gt_view,$S/gt_view2,$S/gt_pool,$S/gt_train,$S/gt_t3d,$S/gt_cover,$S/gt_cad,$S/gt_off --replay-n 3000 > $S/ft21v_q08.log 2>&1 < /dev/null
grep -q FT_DONE $S/ft21v_q08.log || { echo "学習失敗"; exit 1; }
$PY $S/bake_q.py $S/ft21v_q08 $PWD/$S/bake_ft21v 2>&1 | grep -a BAKE_DONE || { echo "焼き込み失敗"; exit 1; }
echo "$(date +%H:%M) 誤差(ft21v)"; QV_OUT=$S/qview_ft21.json MODEL=$PWD/$S/bake_ft21v MODELP=$PWD/$S/bake_ft21v $PY $S/qview.py $S/gt_view_ho 2>&1 | grep -a "n \|QVIEW\|Error"
[ -d $N ] || { cp -R work/t3sub_k $N && rm -rf $N/__pycache__; }; ln -sfn $PWD/$S/bake_ft21v $N/model_weights/qwen; ln -sfn $PWD/$S/bake_ft21v $N/model_weights/qwen_place
[ "$(readlink $N/model_weights/qwen)" = "$PWD/$S/bake_ft21v" ] || { echo "張り替え失敗"; exit 1; }
run() { P=(); for k in 0 1; do XENV="T3_CAMNET=1" VIS_ONLY="$6" EXTRA="$5" $S/e2eqx.sh $1_$k $N work/t3sub/$2_$k $3 2 $(($4+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $S/fxh/$1_?.out | tr '\n' ' ')"; sleep 20; }
B="--meta work/t3_train/BENCH.json"; C="$B --cond-hard --cond-seed 951"; H=work/t3_gtr_init_h
run n_n cs $H 8891 "$C" noise; run n_3 cs $H 8893 "$C" ""; run n_u40 g17_u40 work/t3_u55_init 8895 "$B" ""
echo "$(date +%H:%M) FT21_DONE"
