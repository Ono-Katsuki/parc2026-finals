#!/bin/bash
# ★ 11/20 06:40 Pod の 3 本目以降のレグ(run7.sh は b が走っている間は書き換えない → 別の台本)。
#   きっかけ: ft23a(1 周)は全重ね c7_ho で 掴む 2.1→1.5cm・置く 2.6→2.2cm と縮んだが、摂動なしの学習外課題 gt_u40 の置く点が 46 中 5 本 3cm の外へ出た(コンロ・引き出し)。
#   送ったリプレイ 4,000 枚のうち摂動なしの画は 875 枚(9%)だけだった → 摂動なしの置き場を全部(gt_pool 2,943・gt_train 600・gt_cover 1,944 = *_f)入れて比べる。
#   usage: nohup bash pod7/run7d.sh <段> > out/run7_<段>.log 2>&1 &    段 = d(1 周・lr 1e-4・ft22v から)| e(2 周・同じデータ)   印 D_DONE / E_DONE
cd /workspace/p7 || exit 1; mkdir -p out; export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
B=Qwen/Qwen3.5-0.8B; RF=gt_view,gt_view2,gt_view3,gt_view_nz,gt_pool_f,gt_train_f,gt_cover_f; EV="c7_ho gt_u40 gt_view_ho"
ev() { python pod7/qv7.py $B "$1" out/qv_$2.json $EV 2>&1 | grep --line-buffered -E "^c7_|^gt_|QV7_DONE|Error|Traceback" ; }
ft() { python pod7/ft7.py $B out/$1 --resume ft22v_q08 --data c7_all,$RF --epochs $2 --lr $3 2>&1 | grep --line-buffered -E "学習の例|例:|重みの型|step [0-9]*00/|FT_DONE|Error|Traceback"
       [ -f out/$1/adapter_model.safetensors ] || { echo "★ LoRA が無い"; exit 1; }; ev out/$1 $1; }
case "$1" in
  d) ft ft23d 1 1e-4; echo D_DONE ;;
  e) ft ft23e 2 1e-4; echo E_DONE ;;
esac
