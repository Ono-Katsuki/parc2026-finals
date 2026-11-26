#!/bin/bash
# ★ 11/20 Jev 化 2(jev8.py): ft23b を本体に、特徴の取り置き → 頭の学習 → 生成と対で比べる。印 J8_DONE
cd /workspace/p7 || exit 1; export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
python pod7/jev8.py feat Qwen/Qwen3.5-0.8B out/ft23b out/j8b --train c7_all,gt_view,gt_view2,gt_view3,gt_view_nz,gt_pool_f,gt_train_f,gt_cover_f --qv out/qv_ft23b.json 2>&1 | grep --line-buffered -E "答えの|枚|FEAT_DONE|Error|Traceback"
[ -f out/j8b/tr_qp.npy ] || { echo "★ 特徴が無い"; exit 1; }
python pod7/jev8.py head out/j8b --epochs 40 2>&1 | grep --line-buffered -E "学習|ep |層|JEV8_DONE|Error|Traceback"
echo J8_DONE
