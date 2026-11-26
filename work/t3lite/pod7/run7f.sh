#!/bin/bash
# ★ 11/20 09:40 レグ f = b と同じ作り(ft22v から 2 周・lr 1e-4・c7_all + 置き場 7 つ)で、物が画面の外の画も捨てずに外の座標のまま教える(FT_OFF=1)。
#   きっかけ: 全重ねの通しの最初の画で、掴む点の大外し 15 本中 13 本が「物が画面の外(正解が縁に張り付き)」。ft7.py は物が外の画を学習から捨てていた(c7_all の約 1 割)。
#   usage: nohup bash pod7/run7f.sh > out/run7_f.log 2>&1 &    印 F_DONE
cd /workspace/p7 || exit 1; mkdir -p out; export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
B=Qwen/Qwen3.5-0.8B; RP=gt_view,gt_view2,gt_view3,gt_view_nz,gt_pool,gt_train,gt_cover; EV="c7_ho gt_u40 gt_view_ho"
FT_OFF=1 python pod7/ft7.py $B out/ft23f --resume ft22v_q08 --data c7_all,$RP --epochs 2 --lr 1e-4 2>&1 | grep --line-buffered -E "学習の例|例:|重みの型|step [0-9]*00/|FT_DONE|Error|Traceback"
[ -f out/ft23f/adapter_model.safetensors ] || { echo "★ LoRA が無い"; exit 1; }
python pod7/qv7.py $B out/ft23f out/qv_ft23f.json $EV 2>&1 | grep --line-buffered -E "^c7_|^gt_|QV7_DONE|Error|Traceback"; echo F_DONE
