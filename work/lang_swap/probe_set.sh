#!/bin/zsh
# 10/02 プローブ用の別データ(学習の手本から外した 10 変種 = 指示の差し替えテストの変種)を作って HF へ。R1 のプローブが終わってから(Mac の RAM)
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
until grep -q "プローブ rc=" work/logs/lang_post_gen.log 2>/dev/null; do sleep 30; done
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" PYTHONUNBUFFERED=1
say "プローブ用データ 開始"
./venv/bin/python work/lang_swap/swap_replay.py --include work/evalcfg/lang_swap_tasks.txt --variants 1 --per-variant 4 --seed 3 \
    --out work/pool_lang_probe --workdir /tmp/lang_probe_wd > work/logs/lang_probe_set.log 2>&1
say "$(grep LANG_SWAP_DONE work/logs/lang_probe_set.log)"
HF_TOKEN=$(cat ~/.hf_token_data2) ./venv/bin/python - <<'PY'
import os
from huggingface_hub import HfApi
HfApi(token=os.environ["HF_TOKEN"]).upload_folder(repo_id="HF_DATA2_USER/parc2026-data2", repo_type="dataset", folder_path="work/pool_lang_probe",
    path_in_repo="pool_lang_probe", commit_message="pool_lang_probe: プローブ用(学習から外した 10 変種、10/02)")
print("UPLOAD_DONE")
PY
say "プローブ用データの HF: 終了"
