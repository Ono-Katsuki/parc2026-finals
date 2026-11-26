#!/bin/bash
# ★ 11/04 B(Qwen3.5-4B を本体にした VLA)を空いた時間で。4B の LoRA(pod_t3g.sh)が終わってから。step は 20:30 JST(11:30 UTC)までの時間から、1 step 3 秒の見込みで決める。
#   終わったら u40・cond3 を測って HF(t3lite/vla_q4b)へ。遅いので学習量は配合の 1 周に届かない見込み(11/04 ベンチ 5.5 秒/step・T2 と重ねて)。
set -uo pipefail
P=$HOME/data/parc; K=/work/kit; PY=$HOME/venv_pi/bin/python; O=/work/vla/q4b; L=/work/vla/q4b.log; mkdir -p $O
say() { echo "$(date -u '+%m/%d %H:%M:%S') vla: $*"; }
until grep -qE 'T3G_DONE|★ T3G|★ 画面' /work/t3g/run.log; do sleep 60; done
END=$(date -d '2026-11-04 11:30 UTC' +%s); LEFT=$(( END - $(date +%s) )); STEPS=$(( LEFT * 10 / 25 ))   # batch 16・fla・最後の 8 層で 1 step 約 2.5 秒の見込み; [ $STEPS -gt 500 ] || { say "★ 時間が足りない($LEFT 秒)"; exit 1; }
say "学習 $STEPS step(batch 16・残り $(( LEFT / 60 )) 分)"
export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
cd $K
( while [ "$(date +%s)" -lt "$END" ]; do sleep 60; done; touch $O/STOP ) &
W=$!
$PY oft_gpu/pod1103/vla_qwen.py train --mix /work/t3mix/mix --out $O --stride 9 --workers 8 --steps $STEPS --ckpt 2000 --batch 16 --gpu-gb 30 --last-k 8 $( [ -f /work/t3g/ft_q4b/adapter_model.safetensors ] && echo --base-adapter /work/t3g/ft_q4b ) 2>&1 | grep -vE "Warn|warn|Loading|it/s" >> $L
kill $W 2>/dev/null
[ -f $O/final/head.pt ] || { say "★ 学習が落ちた"; tail -5 $L; exit 1; }
HF_TOKEN=$(cat $P/.hf_token_models) HF_HUB_OFFLINE=0 $PY -c "
from huggingface_hub import HfApi
HfApi().upload_folder(folder_path='$O/final', path_in_repo='t3lite/vla_q4b', repo_id='HF_MODELS_USER/parc2026-models', repo_type='dataset', commit_message='pod1104 Qwen3.5-4B VLA'); print('HF_OK')" | tail -1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONPATH=/work/LIBERO-plus:$K PARC_LIBERO=/work/LIBERO-plus PARC_FIN=/work/finrepo
$PY oft_gpu/pod1103/vla_qwen.py serve --out $O/final --port 8700 > /work/vla/srv.log 2>&1 &
SP=$!
for _ in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:8700/health && break; sleep 5; done
$PY work/eval_t3_policy.py --meta work/t3_train/BENCH.json --server-url http://127.0.0.1:8700 --max-steps 300 --limit 0 --bddl-dir work/t3_u55 --episodes 2 --init-dir work/t3_u55_init --out /work/vla/u40.json > /work/vla/eval_u40.log 2>&1
tail -7 /work/vla/eval_u40.log | tee -a $L
$PY work/eval_t3_policy.py --meta work/t3_train/BENCH.json --server-url http://127.0.0.1:8700 --max-steps 300 --limit 0 --bddl-dir work/t3_cond3 --episodes 1 --cond-hard --cond-seed 951 --init-dir work/t3_cond3_init --out /work/vla/cond3.json > /work/vla/eval_cond3.log 2>&1
tail -7 /work/vla/eval_cond3.log | tee -a $L
kill $SP 2>/dev/null
say "VLA_DONE"
