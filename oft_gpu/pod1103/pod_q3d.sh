#!/bin/bash
# ★ 11/04 Qwen3.5-4B に 3 次元の座標を答えさせる LoRA(道具の手へ渡す)。提出するかはユーザーが規約を見て決める(測定まで)。
K=/work/kit; PY=$HOME/venv_pi/bin/python; G=/work/t3g; cd $K
export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
M=Qwen/Qwen3.5-4B
$PY work/t3lite/vlm_ft3.py $M $G/ft3_q4b --epochs 2 --data $G/gt_tr0,$G/gt_trc1,$G/gt_trc2,$G/gt_trc3 2>&1 | grep --line-buffered -E "学習の例|step [0-9]*00/|FT_DONE|Error|Traceback" | tee -a $G/ft3.log
for t in gt_u40 gt_u40c; do $PY work/t3lite/vlm_ground3.py $M rot180 --adapter $G/ft3_q4b --gt $G/$t 2>&1 | grep -E "Qwen/|秒/枚"; done | tee -a $G/result3.txt
HF_HUB_OFFLINE=0 HF_TOKEN=$(cat $HOME/data/parc/.hf_token_models) $PY -c "
from huggingface_hub import HfApi
HfApi().upload_folder(folder_path='$G/ft3_q4b', path_in_repo='t3lite/ft3_q4b', repo_id='HF_MODELS_USER/parc2026-models', repo_type='dataset', commit_message='pod1104 Qwen3.5-4B LoRA 3D pick/place'); print('HF_OK')" | tail -1
echo Q3D_DONE
