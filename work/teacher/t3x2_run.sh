#!/bin/zsh
# 10/07 夕 T3 の新しい組み合わせを「離して手を引くまで」で作り直す(ユーザーの指示。旧 pool_t3x/pool_t3xj は 82% が掴んだまま終わっていた)。
#   1 回目で 1 本以上できた 47 課題 × (素の 12 + ずらし 24)。出力 work/pool_t3x2 → HF_DATA2_USER の pool_t3x2。終了印 T3X2_DONE
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1 TV1_FF=1 TV1_TNOISE=0.05
M=work/logs/t3x_done.log
say() { echo "$(date '+%m/%d %H:%M') $*"; }
NAMES=$(ls work/pool_t3x/*.npz | xargs -n1 basename | sed 's/__i[0-9]*\.npz$//' | sort -u | tr '\n' '|' | sed 's/|$//')
say "開始 $(echo $NAMES | tr '|' '\n' | wc -l | tr -d ' ') 課題"
for i in 0 1 2 3; do
  nice -n 5 ./venv/bin/python work/teacher/teacher_x.py --tasks work/t3_train --only "$NAMES" --mech "A|D|E" --inits 12 --jitter 2 \
    --seed $((200+i)) --shard $i/4 --out work/pool_t3x2 > work/logs/t3x2_$i.log 2>&1 &
done
wait
say "生成の終わり: $(ls work/pool_t3x2/*.npz 2>/dev/null | wc -l | tr -d ' ') 本 / $(grep -h '===' work/logs/t3x2_[0-3].log | tr '\n' ' ')"
ok=0
for try in 1 2 3; do
  HF_TOKEN=$(cat ~/.hf_token_data2) ./venv/bin/python - work/pool_t3x2 <<'PY' && { ok=1; break; }
import os, sys, glob
from huggingface_hub import HfApi
d = sys.argv[1]; name = os.path.basename(d)
api = HfApi(token=os.environ["HF_TOKEN"])
api.upload_folder(folder_path=d, path_in_repo=name, repo_id="HF_DATA2_USER/parc2026-data2", repo_type="dataset", commit_message=f"add {name}(10/07 T3 の新しい組み合わせ、離すまで・素+ずらし)")
hf = {f.path.split("/")[-1] for f in api.list_repo_tree("HF_DATA2_USER/parc2026-data2", path_in_repo=name, repo_type="dataset") if f.path.endswith(".npz")}
loc = {os.path.basename(p) for p in glob.glob(f"{d}/*.npz")}
print(f"uploaded {name}: HF_DATA2_USER {len(hf)} / 手元 {len(loc)} 一致={loc <= hf}", flush=True)
raise SystemExit(0 if loc <= hf else 1)
PY
  sleep 30
done
[ $ok = 1 ] && say "T3X2_DONE" >> $M || say "T3X2_ABORT" >> $M
