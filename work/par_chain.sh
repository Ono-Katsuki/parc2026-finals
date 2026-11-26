#!/bin/zsh
# 残りの生成を並べて走らせる(2026-09-30、ユーザーの指示)。gap_chain.sh と tail_chain.sh を置き換える。
#   実測: sim を 2〜3 本並べても 1 本あたりの速さはほぼ落ちない(LIBERO-90 の RIS は並走中も 5 変種/分、負荷 3.9/12 コア)。
#   ただし replay_fast は 1 本 4.5GB 使うので、RIS(ris_chain)と合わせて同時 3 本まで:
#     枠 A(すぐ): 静止で壊れる LIBERO-90 12 タスクの長い静止(旧 gap_chain)→ LIBERO-plus の物体位置のずれ(37 × 20)
#     枠 B(lp_ol_chain の後): LIBERO-90 の物体位置のずれ(78 × 10)
#     ris_chain はそのまま(LIBERO-90 の RIS → LIBERO-plus の RIS → 自分で HF_DATA2_USER・マニフェスト・kit)
#   全部終わったら 1 回だけ: HF_DATA2_USER(pool_l90_replay・pool_shift_lp・pool_shift_l90、lp_ol が上げていなければ pool_hrep_ol)→ マニフェスト → kit → ALL_DATA_DONE
#   nohup zsh work/par_chain.sh >> work/logs/par_chain.log 2>&1 &
set -uo pipefail
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1
export MAGICK_HOME=${MAGICK_HOME:-/opt/homebrew}

upload_pool() {  # upload_pool <dir> <説明>: HF_DATA2_USER へ上げて本数を照合(3 回まで)
  local d=$1 msg=$2 name=${1:t} try
  [ -n "$(ls $d/*.npz 2>/dev/null | head -1)" ] || { say "★ $d が空"; return 1; }
  for try in 1 2 3; do
    HF_TOKEN=$(cat ~/.hf_token_data2) ./venv/bin/python - "$d" "$name" "$msg" <<'PY' && return 0
import os, sys, glob
from huggingface_hub import HfApi
d, name, msg = sys.argv[1:4]
api = HfApi(token=os.environ["HF_TOKEN"])
api.upload_folder(folder_path=d, path_in_repo=name, repo_id="HF_DATA2_USER/parc2026-data2", repo_type="dataset", commit_message=f"add {name}({msg})")
hf = {f.path.split("/")[-1] for f in api.list_repo_tree("HF_DATA2_USER/parc2026-data2", path_in_repo=name, repo_type="dataset") if f.path.endswith(".npz")}
loc = {os.path.basename(p) for p in glob.glob(f"{d}/*.npz")}
print(f"uploaded {name}: HF_DATA2_USER {len(hf)} / 手元 {len(loc)}", flush=True)
raise SystemExit(0 if hf == loc else 1)
PY
    say "  ★ $name 失敗 (try $try) → 60 秒後に再試行"; sleep 60
  done
  return 1
}
manifest_kit() {  # manifest_kit <説明>: マニフェストを作り直してコミットし、kit を上げて照合する。$mid に id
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

say "開始"
(
  say "A1) LIBERO-90 の静止で壊れる 12 タスク(150 step 静止)"
  ./venv/bin/python work/replay_fast.py --pool work/pool_human_l90 --tc work/evalcfg/tc_l90.json \
    --cats "Clean|Light Conditions|Background Textures|Camera Viewpoints|Sensor Noise" \
    --variants 10 --per-task 5 --demo-rotate --min-bright 10 --speeds 1.0 --mode open --max-steps 300 --settle 150 \
    --only "$(paste -sd'|' work/evalcfg/l90_unsolvable_base.txt)" --exclude work/evalcfg/l90r_cand.txt --exclude work/evalcfg/l90b_tasks.txt \
    --out work/pool_l90_replay --workdir /tmp/replay_wd_fix12 --seed 7 > work/logs/l90_fix12.log 2>&1
  say "A1 終了 $(tail -1 work/logs/l90_fix12.log)"
  say "A2) LIBERO-plus の物体位置のずれ(37 × 20)"
  ./venv/bin/python work/shift_replay.py --pool work/pool_human_lp40 --suite libero_spatial --skip-base work/evalcfg/unsolvable_base.txt \
    --per-base 20 --out work/pool_shift_lp --workdir /tmp/shift_wd_lp --seed 11 > work/logs/shift_lp.log 2>&1
  say "A2 終了 $(tail -1 work/logs/shift_lp.log)"
) &
(
  say "B) lp_ol_chain の終わりを待つ"
  until grep -E "LP_OL_DONE|★" work/logs/lp_ol_chain.log > /dev/null 2>&1; do sleep 60; done
  while ps -axo command | grep -E "lp_ol_chai[n].sh" > /dev/null; do sleep 30; done
  say "B) LIBERO-90 の物体位置のずれ(78 × 10)"
  ./venv/bin/python work/shift_replay.py --pool work/pool_human_l90 --suite libero_90x --skip-base work/evalcfg/l90_unsolvable_base.txt \
    --per-base 10 --out work/pool_shift_l90 --workdir /tmp/shift_wd_l90 --seed 11 > work/logs/shift_l90.log 2>&1
  say "B 終了 $(tail -1 work/logs/shift_l90.log)"
) &
wait
say "生成は全部終わった。RIS のチェーン(自分で上げてマニフェストを作る)の終わりを待つ"
until grep -E "RIS_CHAIN_DONE|★" work/logs/ris_chain.log > /dev/null 2>&1; do sleep 60; done
while ps -axo command | grep -E "ris_chai[n].sh|lp_ol_chai[n].sh" > /dev/null; do sleep 30; done
say "HF_DATA2_USER へ"
upload_pool work/pool_l90_replay "LIBERO-90 の再生: 静止で壊れる 12 タスクと照明 5 基タスクの補充" || say "★ pool_l90_replay を上げられなかった"
upload_pool work/pool_shift_lp "LIBERO-plus の物体位置のずれ: デモを曲げて追従" || say "★ pool_shift_lp を上げられなかった"
upload_pool work/pool_shift_l90 "LIBERO-90 の物体位置のずれ: デモを曲げて追従" || say "★ pool_shift_l90 を上げられなかった"
grep -E "LP_OL_DONE" work/logs/lp_ol_chain.log > /dev/null 2>&1 || upload_pool work/pool_hrep_ol "LIBERO-plus の物体配置 追加型の人手再生" || say "★ pool_hrep_ol を上げられなかった"
manifest_kit "全データ: 12 タスク・照明の補充・物体位置のずれ" || exit 1
say "ALL_DATA_DONE マニフェスト $mid"
