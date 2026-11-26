#!/bin/zsh
# 10/02 LIBERO-90 の注釈付き再生(補助課題だけ)を作って HF へ。R1 のプローブが終わってから(Mac の RAM)。物差しの id は除外
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
# ★ Mac の RAM: 注釈 3 本 + この 1 本まで(プローブ用データの生成が終わってから)
until grep -q "プローブ用データの HF: 終了" work/logs/lang_probe_set_run.log 2>/dev/null; do sleep 30; done
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" PYTHONUNBUFFERED=1
say "LIBERO-90 の注釈付き再生 開始"
./venv/bin/python work/replay_fast.py --pool work/pool_human_l90 --tc work/evalcfg/tc_l90.json \
    --cats "Light Conditions|Background Textures|Camera Viewpoints|Sensor Noise" --variants 2 --per-task 4 --demo-rotate --min-bright 10 \
    --speeds 1.0 --mode open --max-steps 300 --annot --aux-only \
    --exclude work/evalcfg/l90b_tasks.txt --exclude work/evalcfg/l90r_tasks.txt --exclude work/evalcfg/l90r_ol_tasks.txt \
    --out work/pool_l90_annot --workdir /tmp/l90_annot_wd --seed 7 > work/logs/l90_annot.log 2>&1
say "$(grep REPLAY_FAST_DONE work/logs/l90_annot.log)"
HF_TOKEN=$(cat ~/.hf_token_data2) ./venv/bin/python - <<'PY'
import os
from huggingface_hub import HfApi
HfApi(token=os.environ["HF_TOKEN"]).upload_folder(repo_id="HF_DATA2_USER/parc2026-data2", repo_type="dataset", folder_path="work/pool_l90_annot",
    path_in_repo="pool_l90_annot", commit_message="pool_l90_annot: LIBERO-90 の注釈付き再生(補助課題だけ、10/02)")
print("UPLOAD_DONE")
PY
say "LIBERO-90 の注釈の HF: 終了"
