#!/bin/zsh
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1 TV1_FF=1 TV1_TNOISE=0.05
R=$(cat /tmp/t3x_rest.txt)
for i in 0 1; do nice -n 5 ./venv/bin/python work/teacher/teacher_x.py --tasks work/t3_train --only "$R" --mech "A|D|E" --inits 12 --shard $i/2 --out work/pool_t3x_rest > work/logs/t3x_rest_$i.log 2>&1 & done
wait
# 途中で落ちた課題の古い手本は同名で上書きされる → 残りの分だけ本体へ移す
mv work/pool_t3x_rest/*.npz work/pool_t3x/ 2>/dev/null
for f in work/pool_t3x_rest/summary_*.json; do mv "$f" work/pool_t3x/summary_rest_${f:t}; done
echo "$(date '+%m/%d %H:%M') 残り完了: $(ls work/pool_t3x/*.npz | wc -l) 本"
HF_TOKEN=$(cat ~/.hf_token_data2) ./venv/bin/python - <<'PY'
import os, glob
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"]); d = "work/pool_t3x"
api.upload_folder(folder_path=d, path_in_repo="pool_t3x", repo_id="HF_DATA2_USER/parc2026-data2", repo_type="dataset", commit_message="add pool_t3x (10/07 T3 new combos)")
hf = {f.path.split("/")[-1] for f in api.list_repo_tree("HF_DATA2_USER/parc2026-data2", path_in_repo="pool_t3x", repo_type="dataset") if f.path.endswith(".npz")}
loc = {os.path.basename(p) for p in glob.glob(f"{d}/*.npz")}
print(f"uploaded pool_t3x: HF_DATA2_USER {len(hf)} / 手元 {len(loc)} 一致={loc <= hf}")
PY
echo "$(date '+%m/%d %H:%M') T3X_DONE" >> work/logs/t3x_done.log
