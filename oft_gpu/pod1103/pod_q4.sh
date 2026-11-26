#!/bin/bash
# ★ 11/04 v4 の LoRA を学習(20:15 JST までに保存)→ Qwen + 道具の手を測る。v3(物の中心)も終わりしだい測る
K=/work/kit; PY=$HOME/venv_pi/bin/python; cd $K; export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
STOP=$(date -d '2026-11-04 11:15 UTC' +%s)
( until grep -q Q3D_DONE /work/q3d.log; do sleep 30; done; [ -f /work/t3g/ft3_q4b/adapter_model.safetensors ] && bash $K/oft_gpu/pod1103/pod_qtool.sh q3 3 /work/t3g/ft3_q4b 8731 >> /work/qt_q3.log 2>&1 ) &
$PY oft_gpu/pod1103/vlm_ft4.py Qwen/Qwen3.5-4B /work/t3g/ft4_q4b --mix /work/t3mix/mix --epochs 1 --stop-at $STOP 2>&1 | grep --line-buffered -E "学習の例|例:|step [0-9]*00/|FT_DONE|Error|Traceback"
[ -f /work/t3g/ft4_q4b/adapter_model.safetensors ] || { echo "★ v4 の LoRA が無い"; exit 1; }
HF_HUB_OFFLINE=0 HF_TOKEN=$(cat $HOME/data/parc/.hf_token_models) $PY -c "
from huggingface_hub import HfApi
HfApi().upload_folder(folder_path='/work/t3g/ft4_q4b', path_in_repo='t3lite/ft4_q4b', repo_id='HF_MODELS_USER/parc2026-models', repo_type='dataset', commit_message='pod1104 Qwen3.5-4B LoRA close/rot/open'); print('HF_OK')" | tail -1
bash $K/oft_gpu/pod1103/pod_qtool.sh q4 4 /work/t3g/ft4_q4b 8732
wait
echo Q4_DONE
