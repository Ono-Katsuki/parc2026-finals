#!/bin/zsh
# RIS のデータを人手デモから作る(2026-09-30、ユーザーの指示)。
# replay_fast --ris-approach: init で消える RIS の姿勢(MountedPanda{N})に腕を戻し、人手デモの開始姿勢へ滑らかに寄せてから再生。
#   1) LIBERO-90: 全 RIS 変種 × 5 本 → work/pool_l90_ris
#   2) LIBERO-plus: 基タスクあたり 20 変種 × 5 本 → work/pool_hrep_ris
#   3) HF_DATA2_USER へ上げて本数を照合 → R2 マニフェストを作り直して kit を上げ直す(任意のプールとして入る)
# LIBERO-90 の追加再生(l90_replay_more.sh)とマニフェストの確定(r2_finalize_manifest.sh)の後に流す。
#   nohup zsh work/ris_chain.sh >> work/logs/ris_chain.log 2>&1 &
set -uo pipefail
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1
export MAGICK_HOME=${MAGICK_HOME:-/opt/homebrew}
say "待機: LIBERO-90 の追加再生とマニフェストの確定"
# ★ grep -q + pipefail は待たずに抜けるので出力を捨てる形
until grep -E "R2_MANIFEST_FINAL|★" work/logs/r2_finalize_manifest.log > /dev/null 2>&1; do sleep 120; done
while ps -axo command | grep -E "replay_fas[t].py|l90_replay_mor[e].sh|r2_finalize_manifes[t].sh" > /dev/null; do sleep 60; done
say "開始($(tail -1 work/logs/r2_finalize_manifest.log))"

say "1) LIBERO-90 の RIS"
./venv/bin/python work/replay_fast.py --pool work/pool_human_l90 --tc work/evalcfg/tc_l90.json --cats "Robot Initial States" \
  --variants 0 --per-task 5 --demo-rotate --speeds 1.0 --mode open --ris-approach --max-steps 300 \
  --exclude work/evalcfg/l90r_cand.txt --skip-base work/evalcfg/l90_unsolvable_base.txt \
  --out work/pool_l90_ris --workdir /tmp/replay_wd_ris_l90 --seed 5 > work/logs/l90_ris.log 2>&1
say "   $(tail -1 work/logs/l90_ris.log)"

say "2) LIBERO-plus の RIS"
./venv/bin/python work/replay_fast.py --pool work/pool_human_lp40 --tc work/evalcfg/tc.json --cats "Robot Initial States" \
  --variants 20 --per-task 5 --demo-rotate --speeds 1.0 --mode open --ris-approach --max-steps 300 \
  --exclude work/evalcfg/t2_tasks.txt --exclude work/evalcfg/t1_ruler_tasks.txt \
  --exclude work/evalcfg/t2b_tasks.txt --exclude work/evalcfg/t1b_tasks.txt \
  --exclude-csv work/eval7/eval_set_7cat.csv --exclude-csv work/eval7/eval_set_7cat_confirm.csv --exclude-csv work/eval7/eval_set_noise_strat.csv \
  --skip-base work/evalcfg/unsolvable_base.txt \
  --out work/pool_hrep_ris --workdir /tmp/replay_wd_ris_lp --seed 5 > work/logs/hrep_ris.log 2>&1
say "   $(tail -1 work/logs/hrep_ris.log)"

say "3) HF_DATA2_USER へ"
for d in work/pool_l90_ris work/pool_hrep_ris; do
  [ -n "$(ls $d/*.npz 2>/dev/null | head -1)" ] || { say "★ $d が空"; continue; }
  name=${d:t}
  for try in 1 2 3; do
    HF_TOKEN=$(cat ~/.hf_token_data2) ./venv/bin/python - "$d" "$name" <<'PY' && break
import os, sys, glob
from huggingface_hub import HfApi
d, name = sys.argv[1:3]
api = HfApi(token=os.environ["HF_TOKEN"])
api.upload_folder(folder_path=d, path_in_repo=name, repo_id="HF_DATA2_USER/parc2026-data2", repo_type="dataset",
                  commit_message=f"add {name}(RIS: 姿勢を戻して寄せてから人手デモを再生)")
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
git add work/evalcfg/r2_manifest.json && git commit -q -m "R2 マニフェスト $mid(RIS の寄せ+再生 2 プールを追加)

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
say "RIS_CHAIN_DONE マニフェスト $mid"
