#!/bin/zsh
# 取りこぼした変種を作り直す + LIBERO-90 の見た目 4 カテゴリの補充(2026-09-30、ユーザーの指示)。
#   ★ replay_fast は出力名を tid[:110] にしていたので、長い基タスク名の変種(視点・RIS 番号・ノイズ番号)が同じ名前になり 2 本目以降が
#     「済み」で飛ばされていた(LIBERO-plus 1,022 変種・LIBERO-90 303 変種が該当しうる。ノイズ・RIS が中心)。shift_replay は level が上書き。
#     名前は一意(長い id は切った名前 + ハッシュ)、「済み」は中身の task_id で判定するように直した(以前の計画を同じ seed で流し直すと取りこぼしだけ作る)。
#   枠 A: LIBERO-plus の人手再生(照明/背景/カメラ/ノイズ、seed 3 の計画 → 取りこぼし 268 変種)
#   枠 B: LIBERO-90 の見た目 4 カテゴリの補充(基タスクあたり 6 変種、LIBERO-90 の割合を 25% に)→ LIBERO-90 の RIS(seed 5 の計画の取りこぼし)
#   枠 C: LIBERO-plus の RIS(seed 5)→ 物体配置 追加型(seed 21 / 22)→ 物体位置のずれ(名前の長い基タスクだけ、seed 11)
#   終わったら HF_DATA2_USER へ上げ、box がまだ始まっていなければ(work/BOX_STARTED が無ければ)マニフェストと kit を作り直す(FIX_DATA_DONE)。
#   box が始まっていたら、配合が変わると続きからの学習が合わなくなるのでマニフェストは変えない(データは後のレッグ用に上げるだけ)。
#   nohup zsh work/fix_chain.sh >> work/logs/fix_chain.log 2>&1 &
set -uo pipefail
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1
export MAGICK_HOME=${MAGICK_HOME:-/opt/homebrew}
RULER_LP=(--exclude work/evalcfg/t2_tasks.txt --exclude work/evalcfg/t1_ruler_tasks.txt --exclude work/evalcfg/t2b_tasks.txt --exclude work/evalcfg/t1b_tasks.txt
          --exclude-csv work/eval7/eval_set_7cat.csv --exclude-csv work/eval7/eval_set_7cat_confirm.csv --exclude-csv work/eval7/eval_set_noise_strat.csv)

upload_pool() {  # upload_pool <dir> <説明>: HF_DATA2_USER へ上げて本数を照合(3 回まで)
  local d=$1 msg=$2 name=${1:t} try
  [ -n "$(ls $d/*.npz 2>/dev/null | head -1)" ] || { say "★ $d が空"; return 1; }
  for try in 1 2 3; do
    HF_TOKEN=$(cat ~/.hf_token_data2) ./venv/bin/python - "$d" "$name" "$msg" <<'PY' && return 0
import os, sys, glob
from huggingface_hub import HfApi
d, name, msg = sys.argv[1:4]
api = HfApi(token=os.environ["HF_TOKEN"])
api.upload_folder(folder_path=d, path_in_repo=name, repo_id="HF_DATA2_USER/parc2026-data2", repo_type="dataset", allow_patterns=["*.npz"], commit_message=f"add {name}({msg})")
hf = {f.path.split("/")[-1] for f in api.list_repo_tree("HF_DATA2_USER/parc2026-data2", path_in_repo=name, repo_type="dataset") if f.path.endswith(".npz")}
loc = {os.path.basename(p) for p in glob.glob(f"{d}/*.npz")}
print(f"uploaded {name}: HF_DATA2_USER {len(hf)} / 手元 {len(loc)}", flush=True)
raise SystemExit(0 if hf == loc else 1)
PY
    say "  ★ $name 失敗 (try $try) → 60 秒後に再試行"; sleep 60
  done
  return 1
}
manifest_kit() {  # manifest_kit <説明>
  ./venv/bin/python work/make_r2_manifest.py || { say "★ マニフェストの作成に失敗"; return 1; }
  mid=$(./venv/bin/python -c "import json; print(json.load(open('work/evalcfg/r2_manifest.json'))['id'])")
  git add work/evalcfg/r2_manifest.json && git commit -q -m "R2 マニフェスト $mid($1)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && say "コミット $(git log --oneline -1)"
  HF_TOKEN=$(cat ~/.hf_token_main) bash oft_gpu/pack_payload.sh kit 2>&1 | grep -E "done|rror"
  HF_TOKEN=$(cat ~/.hf_token_main) ./venv/bin/python - "$mid" <<'PY' || { say "★ kit の照合に失敗"; return 1; }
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
}

# 名前が 110 字を超える id を持ちうる LIBERO-plus の基タスク(物体位置のずれの level が上書きされた側)
./venv/bin/python - <<'PY'
import glob, json, os
import numpy as np
out = []
for f in sorted(glob.glob("work/pool_human_lp40/*.npz")):
    b = json.loads(str(np.load(f, allow_pickle=True)["meta"]))["task_id"]
    if len(b) + len("_level5_sample100") > 110:
        out.append(os.path.basename(f)[:-4])
open("/tmp/fix_long_lp_bases.txt", "w").write("\n".join(out) + "\n")
print(f"名前の長い LIBERO-plus 基タスク {len(out)}")
PY
say "開始"
(
  say "A) LIBERO-plus の人手再生(seed 3 の計画の取りこぼし)"
  ./venv/bin/python work/replay_fast.py --pool work/pool_human_lp40 --tc work/evalcfg/tc.json \
    --cats "Light Conditions|Background Textures|Camera Viewpoints|Sensor Noise" --variants 40 --per-task 5 --demo-rotate --min-bright 10 --speeds 1.0 --mode open \
    "${RULER_LP[@]}" --skip-base work/evalcfg/unsolvable_base.txt --out work/pool_hrep_lp --workdir /tmp/replay_wd_fixA --seed 3 > work/logs/fix_hrep_lp.log 2>&1
  say "A 終了 $(tail -1 work/logs/fix_hrep_lp.log)"
) &
(
  say "B1) LIBERO-90 の見た目 4 カテゴリの補充(基タスクあたり 6 変種)"
  ./venv/bin/python work/replay_fast.py --pool work/pool_human_l90 --tc work/evalcfg/tc_l90.json \
    --cats "Light Conditions|Background Textures|Camera Viewpoints|Sensor Noise" --variants 6 --per-task 5 --demo-rotate --min-bright 10 --speeds 1.0 --mode open --max-steps 300 \
    --exclude work/evalcfg/l90r_cand.txt --exclude work/evalcfg/l90b_tasks.txt --skip-base work/evalcfg/l90_unsolvable_base.txt \
    --out work/pool_l90_replay --workdir /tmp/replay_wd_fixB1 --seed 41 > work/logs/fix_l90_topup.log 2>&1
  say "B1 終了 $(tail -1 work/logs/fix_l90_topup.log)"
  say "B2) LIBERO-90 の RIS(seed 5 の計画の取りこぼし)"
  ./venv/bin/python work/replay_fast.py --pool work/pool_human_l90 --tc work/evalcfg/tc_l90.json --cats "Robot Initial States" \
    --variants 0 --per-task 5 --demo-rotate --speeds 1.0 --mode open --ris-approach --max-steps 300 \
    --exclude work/evalcfg/l90r_cand.txt --exclude work/evalcfg/l90b_tasks.txt --skip-base work/evalcfg/l90_unsolvable_base.txt \
    --out work/pool_l90_ris --workdir /tmp/replay_wd_fixB2 --seed 5 > work/logs/fix_l90_ris.log 2>&1
  say "B2 終了 $(tail -1 work/logs/fix_l90_ris.log)"
) &
(
  say "C1) LIBERO-plus の RIS(seed 5 の計画の取りこぼし)"
  ./venv/bin/python work/replay_fast.py --pool work/pool_human_lp40 --tc work/evalcfg/tc.json --cats "Robot Initial States" \
    --variants 20 --per-task 5 --demo-rotate --speeds 1.0 --mode open --ris-approach --max-steps 300 \
    "${RULER_LP[@]}" --skip-base work/evalcfg/unsolvable_base.txt --out work/pool_hrep_ris --workdir /tmp/replay_wd_fixC1 --seed 5 > work/logs/fix_hrep_ris.log 2>&1
  say "C1 終了 $(tail -1 work/logs/fix_hrep_ris.log)"
  say "C2) 物体配置 追加型(seed 21 / 22 の計画の取りこぼし)"
  ./venv/bin/python work/replay_fast.py --pool work/pool_human_lp40 --tc work/evalcfg/tc.json --cats "Objects Layout" \
    --variants 20 --per-task 8 --demo-rotate --speeds 1.0 --mode open --only "$(paste -sd'|' work/evalcfg/lp_ol_missing_bases.txt)" \
    "${RULER_LP[@]}" --skip-base work/evalcfg/unsolvable_base.txt --out work/pool_hrep_ol --workdir /tmp/replay_wd_fixC2 --seed 21 > work/logs/fix_hrep_ol1.log 2>&1
  ./venv/bin/python work/replay_fast.py --pool work/pool_human_lp40 --tc work/evalcfg/tc.json --cats "Objects Layout" \
    --variants 8 --per-task 5 --demo-rotate --speeds 1.0 --mode open --only "$(paste -sd'|' work/evalcfg/lp_ol_other_bases.txt)" \
    "${RULER_LP[@]}" --skip-base work/evalcfg/unsolvable_base.txt --out work/pool_hrep_ol --workdir /tmp/replay_wd_fixC3 --seed 22 > work/logs/fix_hrep_ol2.log 2>&1
  say "C2 終了 $(tail -1 work/logs/fix_hrep_ol1.log | cut -c1-80) / $(tail -1 work/logs/fix_hrep_ol2.log | cut -c1-80)"
  say "C3) 物体位置のずれ(名前の長い LIBERO-plus 基タスク、seed 11 の計画で上書きされた level)"
  ./venv/bin/python work/shift_replay.py --pool work/pool_human_lp40 --suite libero_spatial --skip-base work/evalcfg/unsolvable_base.txt \
    --only "$(paste -sd'|' /tmp/fix_long_lp_bases.txt)" --per-base 20 --out work/pool_shift_lp --workdir /tmp/shift_wd_fixC4 --seed 11 > work/logs/fix_shift_lp.log 2>&1
  say "C3 終了 $(tail -1 work/logs/fix_shift_lp.log)"
) &
wait
say "生成は全部終わった → HF_DATA2_USER へ"
for d in work/pool_hrep_lp work/pool_l90_replay work/pool_l90_ris work/pool_hrep_ris work/pool_hrep_ol work/pool_shift_lp; do
  upload_pool $d "取りこぼした変種の作り直し・LIBERO-90 の補充" || say "★ ${d:t} を上げられなかった"
done
if [ -e work/BOX_STARTED ]; then
  say "FIX_DATA_UPLOADED(box が始まっているのでマニフェストは変えない。後のレッグ用)"
else
  manifest_kit "取りこぼした変種の作り直し・LIBERO-90 の見た目 4 カテゴリの補充" || exit 1
  say "FIX_DATA_DONE マニフェスト $mid"
fi
