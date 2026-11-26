#!/bin/zsh
# 10/07 T3 の学習データ「新しい組み合わせ」の量産(teacher_x.py、A/D/E、ベンチと同名は除く)。
#   引き出し・電子レンジ・ワインボトルの族は試走で 0/14(取り出せない・倒れる)→ 除く。課題ごとに初期配置 12(順方向の人手デモの終わりの状態)。
#   組み合わせ・言葉の変種の sim(10:15 打ち切り)が終わってから 4 分割で。出力 work/pool_t3x → HF_DATA2_USER の pool_t3x。終了印 work/logs/t3x_done.log
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1 TV1_FF=1 TV1_TNOISE=0.05
M=work/logs/t3x_done.log
say() { echo "$(date '+%m/%d %H:%M') $*"; }
until [ "$(ls work/teacher/hphase_l90/*.npz 2>/dev/null | wc -l | tr -d ' ')" -ge 88 ] || ! pgrep -f "tv1_human_l90.py" > /dev/null; do sleep 60; done
while pgrep -f "replay_fast.py" > /dev/null; do sleep 60; done
say "開始(人手の区間 $(ls work/teacher/hphase_l90/*.npz | wc -l) 基タスク)"
SKIP="drawer|microwave|wine_bottle"
NAMES=$(./venv/bin/python -c "
import json, re, os, glob
m = json.load(open('work/t3_train/BENCH.json')); b = {os.path.basename(f)[:-5] for f in glob.glob('work/t3_bench/*.bddl')}
print('|'.join(n for n in sorted(m) if n[0] in 'ADE' and n not in b and not re.search('$SKIP', n)))")
for i in 0 1 2 3; do
  nice -n 5 ./venv/bin/python work/teacher/teacher_x.py --tasks work/t3_train --only "$NAMES" --mech "A|D|E" --inits 12 --shard $i/4 \
    --out work/pool_t3x > work/logs/t3x_$i.log 2>&1 &
done
wait
say "生成の終わり: $(ls work/pool_t3x/*.npz 2>/dev/null | wc -l | tr -d ' ') 本 / $(grep -h '===' work/logs/t3x_[0-3].log | tr '\n' ' ')"
ok=0
for try in 1 2 3; do
  HF_TOKEN=$(cat ~/.hf_token_data2) ./venv/bin/python - work/pool_t3x <<'PY' && { ok=1; break; }
import os, sys, glob
from huggingface_hub import HfApi
d = sys.argv[1]; name = os.path.basename(d)
api = HfApi(token=os.environ["HF_TOKEN"])
api.upload_folder(folder_path=d, path_in_repo=name, repo_id="HF_DATA2_USER/parc2026-data2", repo_type="dataset", commit_message=f"add {name}(10/07 T3 の新しい組み合わせ、先生 x)")
hf = {f.path.split("/")[-1] for f in api.list_repo_tree("HF_DATA2_USER/parc2026-data2", path_in_repo=name, repo_type="dataset") if f.path.endswith(".npz")}
loc = {os.path.basename(p) for p in glob.glob(f"{d}/*.npz")}
print(f"uploaded {name}: HF_DATA2_USER {len(hf)} / 手元 {len(loc)}", flush=True)
raise SystemExit(0 if loc <= hf else 1)
PY
  sleep 30
done
[ $ok = 1 ] && say "T3X_DONE" >> $M || say "T3X_ABORT" >> $M
