#!/bin/bash
# ★ 11/20 Jev 化 2 の頭(out/j8b)を、通しの最初の画(u40h 全重ね 80・cs60 全重ね 60・u40h 素 80)へ当てて生成と画素で比べる。印 J8E_DONE
cd /workspace/p7 || exit 1; export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
python pod7/qv7.py Qwen/Qwen3.5-0.8B out/ft23b out/qv_e2_ft23b.json e2_u951 e2_c951 e2_ucl 2>&1 | grep --line-buffered -E "^e2_|QV7_DONE|Error|Traceback"
python pod7/jev8.py feat Qwen/Qwen3.5-0.8B out/ft23b out/j8e --qv out/qv_e2_ft23b.json 2>&1 | grep --line-buffered -E "枚|FEAT_DONE|Error|Traceback"
python pod7/jev8.py head out/j8e --load out/j8b 2>&1 | grep --line-buffered -E "層|JEV8_DONE|Error|Traceback"
echo J8E_DONE
