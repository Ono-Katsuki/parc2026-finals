#!/bin/zsh
# ★ 11/16 (1) 素の条件(摂動なし、同じ 30 課題、今の提出は 60/60)で 視点の網 + ft19v(掴む・置く)が下げないか (p) と、遠目の補正器の直しを捨てた版 (q)
#   (2) 置く側の LoRA を ft12p から同じ摂動つきの例で追い学習(ft19p)して焼く。出力 work/t3lite/e2eq_cx.out、印 CX_DONE
cd ~/dev/PARC2026_pre || exit 1; L=work/t2eval/.mac_busy; S=work/t3lite; H=work/t3sub_h; PY=./venv/bin/python
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
until ( set -o noclobber; echo "e2eqcx $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
run() { P=(); for k in 0 1; do XENV="$2" $S/e2eqx.sh $1_$k $H work/t3sub/cs_$k work/t3_gtr_init_h 2 $(($3+k)) > $S/fxh/$1_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  echo "$(date +%H:%M) $1: $(grep -ah '合計' $S/fxh/$1_?.out | tr '\n' ' ')"; }
run cx_p "T3_CAMNET=1" 8805; run cx_q "T3_CAMNET=1 T3_NOFAR=1" 8807
caffeinate -i $PY $S/vlm_ft5.py Qwen/Qwen3.5-0.8B $S/ft19p_q08 --epochs 1 --lr 1e-4 --resume $S/ft12p_q08 --data $S/gt_view --replay $S/gt_pool,$S/gt_train,$S/gt_t3d,$S/gt_cover,$S/gt_cad,$S/gt_off --replay-n 1200 > $S/ft19p_q08.log 2>&1 < /dev/null
grep -q FT_DONE $S/ft19p_q08.log || { echo "学習 ft19p 失敗"; exit 1; }
$PY $S/bake_q.py $S/ft19p_q08 $PWD/$S/bake_ft19p 2>&1 | grep -a BAKE_DONE || { echo "焼き込み失敗"; exit 1; }
echo "$(date +%H:%M) 置く側の測定(掴む ft19v・置く ft19p)"; MODEL=$PWD/$S/bake_ft19v MODELP=$PWD/$S/bake_ft19p $PY $S/qview.py $S/gt_view_ho 2>&1 | grep -a "n \|QVIEW\|Error"
echo "$(date +%H:%M) CX_DONE"
