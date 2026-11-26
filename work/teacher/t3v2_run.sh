#!/bin/zsh
# 10/07 夜 T3 の見た目の変種(照明/背景 × カメラ × ノイズ、ユーザーの指示)。手本のある 59 課題 × 12 回、毎回別の変種。
#   出力 work/pool_t3v2 → HF_DATA2_USER の pool_t3v2。終了印 T3V2_DONE。D 型は配置の種を回すよう修正済み
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1 TV1_FF=1 TV1_TNOISE=0.05
M=work/logs/t3x_done.log
say() { echo "$(date '+%m/%d %H:%M') $*"; }
NAMES=$(ls work/pool_t3x2/*.npz work/pool_t3b/*.npz | xargs -n1 basename | sed "s/__i[0-9]*\.npz$//" | sort -u | tr "\n" "|" | sed "s/|$//")
say "開始 $(echo $NAMES | tr '|' '\n' | wc -l | tr -d ' ') 課題"
for i in 0 1 2 3; do
  nice -n 5 ./venv/bin/python work/teacher/teacher_x.py --tasks work/t3_train --only "$NAMES" --mech "A|D|E" --exclude-bench /nonexistent --inits 12 --vis \
    --seed $((500+i)) --shard $i/4 --out work/pool_t3v2 > work/logs/t3v2_$i.log 2>&1 &
done
wait
say "生成の終わり: $(ls work/pool_t3v2/*.npz 2>/dev/null | wc -l | tr -d ' ') 本 / $(grep -h '===' work/logs/t3v2_[0-3].log | tr '\n' ' ')"
ok=0
for try in 1 2 3; do
  HF_TOKEN=$(cat ~/.hf_token_data2) ./venv/bin/python - work/pool_t3v2 <<'PY' && { ok=1; break; }
import os, sys, glob
from huggingface_hub import HfApi
d = sys.argv[1]; name = os.path.basename(d)
api = HfApi(token=os.environ["HF_TOKEN"])
api.upload_folder(folder_path=d, path_in_repo=name, repo_id="HF_DATA2_USER/parc2026-data2", repo_type="dataset", commit_message=f"add {name}(10/07 T3 の新しい組み合わせ、見た目の変種)")
hf = {f.path.split("/")[-1] for f in api.list_repo_tree("HF_DATA2_USER/parc2026-data2", path_in_repo=name, repo_type="dataset") if f.path.endswith(".npz")}
loc = {os.path.basename(p) for p in glob.glob(f"{d}/*.npz")}
print(f"uploaded {name}: HF_DATA2_USER {len(hf)} / 手元 {len(loc)} 一致={loc <= hf}", flush=True)
raise SystemExit(0 if loc <= hf else 1)
PY
  sleep 30
done
[ $ok = 1 ] && say "T3V2_DONE" >> $M || say "T3V2_ABORT" >> $M
