#!/bin/zsh
# LIBERO-90 の人手再生を増やす(2026-09-30)。
# l90r で f5rep 27k は 11/152 = 7.2%(同じモデルが LIBERO-plus の t1r では 89%)= LIBERO-90 のタスク自体を知らない。
# 1 回目(l90_replay_chain.sh、基タスクあたり 10 変種 × 5 本)で使った変種と物差し候補を除き、残りの全変種
# (Light/背景/カメラ/ノイズ、基タスクあたり約 28)× 5 本を同じ pool_l90_replay に足す。
# 重複除去の鍵を (task_id, 行動列) にした(ef91410)ので、同じデモの別場面再生もすべて学習に入る。
# LIBERO-plus の再生(lp_replay_chain)とそのアップロード(upload_hrep_pools)が終わってから流す。
#   nohup zsh work/l90_replay_more.sh >> work/logs/l90_replay_more_chain.log 2>&1 &
set -uo pipefail
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1
export MAGICK_HOME=${MAGICK_HOME:-/opt/homebrew}   # 動きぶれ(Sensor Noise)に要る
say "待機: LIBERO-plus の再生と HF_DATA2_USER へのアップロード"
# ★ grep -q + pipefail は待たずに抜けるので出力を捨てる形
while ps -axo command | grep -E "lp_replay_chai[n].sh|upload_hrep_pool[s].sh|replay_fas[t].py" > /dev/null; do sleep 60; done
used=work/evalcfg/l90_replay_used_variants.txt
./venv/bin/python - "$used" <<'PY'
import glob, json, sys
import numpy as np
ids = sorted({json.loads(str(np.load(f, allow_pickle=True)["meta"]))["task_id"] for f in glob.glob("work/pool_l90_replay/*.npz")})
open(sys.argv[1], "w").write("\n".join(ids) + "\n")
print(len(ids), "変種")
PY
n0=$(ls work/pool_l90_replay/*.npz | wc -l | tr -d ' ')
say "1 回目の変種 $(wc -l < $used | tr -d ' ') を除外して開始(今 $n0 ファイル)"
./venv/bin/python work/replay_fast.py --pool work/pool_human_l90 --tc work/evalcfg/tc_l90.json \
  --cats "Light Conditions|Background Textures|Camera Viewpoints|Sensor Noise" \
  --variants 0 --per-task 5 --demo-rotate --min-bright 10 --speeds 1.0 --mode open --max-steps 300 \
  --exclude work/evalcfg/l90r_cand.txt --exclude "$used" --skip-base work/evalcfg/l90_unsolvable_base.txt \
  --out work/pool_l90_replay --workdir /tmp/replay_wd_l90b --seed 2 > work/logs/l90_replay_more.log 2>&1
tail -2 work/logs/l90_replay_more.log
n1=$(ls work/pool_l90_replay/*.npz | wc -l | tr -d ' ')
say "L90_MORE_DONE $n0 → $n1 ファイル"
for try in 1 2 3; do
  HF_TOKEN=$(cat ~/.hf_token_data2) ./venv/bin/python - <<'PY' && break
import os
from huggingface_hub import HfApi
HfApi(token=os.environ["HF_TOKEN"]).upload_folder(folder_path="work/pool_l90_replay", path_in_repo="pool_l90_replay",
                                                  repo_id="HF_DATA2_USER/parc2026-data2", repo_type="dataset",
                                                  commit_message="add pool_l90_replay 追加分(残り全変種 × 5 本)")
print("uploaded pool_l90_replay", flush=True)
PY
  say "  ★ 失敗 (try $try) → 60 秒後に再試行"; sleep 60
done
say "L90_MORE_UPLOADED"
