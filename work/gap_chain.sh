#!/bin/zsh
# Claude が作れる抜けたデータを作る(2026-09-30、ユーザーの指示)。RIS のチェーンの後に流す。
#   ★ 09/30 摂動の組み合わせ(T3 向けの候補)は外した(ユーザーの指示)。
#     道具(make_combo_variants.py / tc_*_combo.json)は残す。作るなら replay_fast --tc work/evalcfg/tc_l90_combo.json --cats Composite
#   2) LIBERO-90 の静止で壊れる 12 タスク: 物体が落ち着くまで 150 step 静止してから再生 → pool_l90_replay に足す
#      (init で物体が重なっていて弾ける。試走 18/27、SCENE2 butter は 0/9 で衝突ではなく失敗)
#   3) HF_DATA2_USER へ上げて本数を照合 → R2 マニフェストを作り直して kit を上げ直す
#   nohup zsh work/gap_chain.sh >> work/logs/gap_chain.log 2>&1 &
set -uo pipefail
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1
export MAGICK_HOME=${MAGICK_HOME:-/opt/homebrew}
say "待機: RIS のチェーン(RIS_CHAIN_DONE)"
# ★ grep -q + pipefail は待たずに抜けるので出力を捨てる形
until grep -E "RIS_CHAIN_DONE|★" work/logs/ris_chain.log > /dev/null 2>&1; do sleep 120; done
while ps -axo command | grep -E "replay_fas[t].py|ris_chai[n].sh" > /dev/null; do sleep 60; done
say "開始($(tail -1 work/logs/ris_chain.log))"
RULER_LP=(--exclude work/evalcfg/t2_tasks.txt --exclude work/evalcfg/t1_ruler_tasks.txt --exclude work/evalcfg/t2b_tasks.txt --exclude work/evalcfg/t1b_tasks.txt
          --exclude-csv work/eval7/eval_set_7cat.csv --exclude-csv work/eval7/eval_set_7cat_confirm.csv --exclude-csv work/eval7/eval_set_noise_strat.csv)

say "2) LIBERO-90 の静止で壊れる 12 タスク(150 step 静止)"
only=$(paste -sd'|' work/evalcfg/l90_unsolvable_base.txt)
./venv/bin/python work/replay_fast.py --pool work/pool_human_l90 --tc work/evalcfg/tc_l90.json \
  --cats "Clean|Light Conditions|Background Textures|Camera Viewpoints|Sensor Noise" \
  --variants 10 --per-task 5 --demo-rotate --min-bright 10 --speeds 1.0 --mode open --max-steps 300 --settle 150 \
  --only "$only" --exclude work/evalcfg/l90r_cand.txt \
  --out work/pool_l90_replay --workdir /tmp/replay_wd_fix12 --seed 7 > work/logs/l90_fix12.log 2>&1
say "   $(tail -1 work/logs/l90_fix12.log)"

say "3) HF_DATA2_USER へ"
for d in work/pool_l90_replay; do
  [ -n "$(ls $d/*.npz 2>/dev/null | head -1)" ] || { say "★ $d が空"; continue; }
  name=${d:t}
  for try in 1 2 3; do
    HF_TOKEN=$(cat ~/.hf_token_data2) ./venv/bin/python - "$d" "$name" <<'PY' && break
import os, sys, glob
from huggingface_hub import HfApi
d, name = sys.argv[1:3]
api = HfApi(token=os.environ["HF_TOKEN"])
api.upload_folder(folder_path=d, path_in_repo=name, repo_id="HF_DATA2_USER/parc2026-data2", repo_type="dataset",
                  commit_message=f"add {name}(静止で壊れる 12 タスクの長い静止)")
hf = {f.path.split("/")[-1] for f in api.list_repo_tree("HF_DATA2_USER/parc2026-data2", path_in_repo=name, repo_type="dataset") if f.path.endswith(".npz")}
loc = {os.path.basename(p) for p in glob.glob(f"{d}/*.npz")}
print(f"uploaded {name}: HF_DATA2_USER {len(hf)} / 手元 {len(loc)}", flush=True)
raise SystemExit(0 if hf == loc else 1)
PY
    say "  ★ 失敗 (try $try) → 60 秒後に再試行"; sleep 60
  done
done

say "4) マニフェストと kit"
./venv/bin/python work/make_r2_manifest.py || { say "★ マニフェストの作成に失敗"; exit 1; }
mid=$(./venv/bin/python -c "import json; print(json.load(open('work/evalcfg/r2_manifest.json'))['id'])")
git add work/evalcfg/r2_manifest.json && git commit -q -m "R2 マニフェスト $mid(壊れる 12 タスクを追加)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && say "コミット $(git log --oneline -1)"
HF_TOKEN=$(cat ~/.hf_token_main) bash oft_gpu/pack_payload.sh kit 2>&1 | grep -E "done|rror"
HF_TOKEN=$(cat ~/.hf_token_main) ./venv/bin/python - "$mid" <<'PY' || { say "★ kit の照合に失敗"; exit 1; }
import hashlib, os, sys, json, subprocess, tempfile
from huggingface_hub import HfApi
info = HfApi().get_paths_info("katsukiono/parc2026-box", ["code/kit.tar.zst"], repo_type="dataset")[0]
p = os.path.expanduser("~/dev/parc_payload/code/kit.tar.zst")
h = hashlib.sha256(open(p, "rb").read()).hexdigest()
with tempfile.TemporaryDirectory() as td:
    subprocess.run(f"zstd -dc {p} | tar -xf - -C {td} work/evalcfg/r2_manifest.json", shell=True, check=True)
    kid = json.load(open(f"{td}/work/evalcfg/r2_manifest.json"))["id"]
print(f"kit HF {info.lfs.sha256[:12]} / 手元 {h[:12]} / kit 内のマニフェスト {kid}")
raise SystemExit(0 if info.lfs.sha256 == h and kid == sys.argv[1] else 1)
PY
say "GAP_CHAIN_DONE マニフェスト $mid"
