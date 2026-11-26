#!/bin/bash
# v4 の LoRA を土台に v5 を 21:00 JST まで → u40・cond3
K=/work/kit; PY=$HOME/venv_pi/bin/python; O=/work/qt; cd $K; export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONPATH=/work/LIBERO-plus:$K PARC_LIBERO=/work/LIBERO-plus PARC_FIN=/work/finrepo MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0
until [ -f /work/t3g/ft4_q4b/adapter_model.safetensors ]; do sleep 30; done
STOP=$(date -d '2026-11-04 12:00 UTC' +%s)
$PY oft_gpu/pod1103/vlm_ft5.py Qwen/Qwen3.5-4B /work/t3g/ft5_q4b --mix /work/t3mix/mix --init-adapter /work/t3g/ft4_q4b --stop-at $STOP 2>&1 | grep --line-buffered -E "学習の例|例:|step [0-9]*00/|FT_DONE|Error|Traceback"
[ -f /work/t3g/ft5_q4b/adapter_model.safetensors ] || { echo "★ v5 の LoRA が無い"; exit 1; }
HF_HUB_OFFLINE=0 HF_TOKEN=$(cat $HOME/data/parc/.hf_token_models) $PY -c "
from huggingface_hub import HfApi
HfApi().upload_folder(folder_path='/work/t3g/ft5_q4b', path_in_repo='t3lite/ft5_q4b', repo_id='HF_MODELS_USER/parc2026-models', repo_type='dataset', commit_message='pod1104 Qwen3.5-4B LoRA move'); print('HF_OK')" | tail -1
$PY oft_gpu/pod1103/qwen_move.py --adapter /work/t3g/ft5_q4b --port 8740 > $O/srv_q5.log 2>&1 &
SP=$!
for _ in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:8740/health && break; grep -q Traceback $O/srv_q5.log && break; sleep 5; done
$PY work/eval_t3_policy.py --meta work/t3_train/BENCH.json --server-url http://127.0.0.1:8740 --max-steps 300 --limit 0 --bddl-dir work/t3_u55 --episodes 2 --init-dir work/t3_u55_init --out $O/u40_q5.json > $O/eval_u40_q5.log 2>&1
tail -6 $O/eval_u40_q5.log; grep -oE "累計 [0-9]+/[0-9]+" $O/eval_u40_q5.log | tail -1
kill $SP; echo Q5_DONE
