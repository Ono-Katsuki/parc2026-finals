#!/bin/zsh
# 抜けたデータの残り(2026-09-30)。shift_chain.sh を置き換える: LIBERO-plus を先に仕上げてから LIBERO-90。
#   (ユーザーの指示→ 物体配置の人手データを lp_ol_chain.sh で追加したので並べ直し)
#   1) LIBERO-plus の物体位置のずれ(shift_replay、解ける 37 基タスク × 20。試走 4/10)→ work/pool_shift_lp
#   2) HF_DATA2_USER へ(pool_shift_lp、lp_ol_chain が上げていなければ pool_hrep_ol も)→ マニフェスト → kit。LP_DATA_DONE
#      (ここで box を始めれば LIBERO-plus 側は全部そろっている)
#   3) LIBERO-90 の物体位置のずれ(78 基タスク × 10)→ HF_DATA2_USER → マニフェスト → kit。SHIFT_CHAIN_DONE / ALL_DATA_DONE
#      ★ 20 → 10 に減らした: 配合で LIBERO-90 は各カテゴリの LIBERO-plus の 1/3 まで(物体配置は約 1,100 本)で、
#        追加型の再生 1,107 本(jerk 選抜後 約 830)+ ずれ 10 本/基タスク(約 470)で埋まる。20 本にしても量は増えず選択肢が増えるだけ
#   nohup zsh work/tail_chain.sh >> work/logs/tail_chain.log 2>&1 &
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

say "待機: gap_chain(GAP_CHAIN_DONE)と lp_ol_chain(LP_OL_DONE)"
# ★ grep -q + pipefail は待たずに抜けるので出力を捨てる形
until grep -E "GAP_CHAIN_DONE|★" work/logs/gap_chain.log > /dev/null 2>&1; do sleep 120; done
until grep -E "LP_OL_DONE|★" work/logs/lp_ol_chain.log > /dev/null 2>&1; do sleep 120; done
while ps -axo command | grep -E "replay_fas[t].py|shift_repla[y].py|gap_chai[n].sh|lp_ol_chai[n].sh" > /dev/null; do sleep 60; done
say "開始(gap: $(tail -1 work/logs/gap_chain.log) / lp_ol: $(tail -1 work/logs/lp_ol_chain.log))"

say "1) LIBERO-plus の物体位置のずれ(37 基タスク × 20)"
./venv/bin/python work/shift_replay.py --pool work/pool_human_lp40 --suite libero_spatial --skip-base work/evalcfg/unsolvable_base.txt \
  --per-base 20 --out work/pool_shift_lp --workdir /tmp/shift_wd_lp --seed 11 > work/logs/shift_lp.log 2>&1
say "   $(tail -1 work/logs/shift_lp.log)"

say "2) HF_DATA2_USER へ → マニフェスト → kit"
upload_pool work/pool_shift_lp "LIBERO-plus の物体位置のずれ: デモを曲げて追従" || say "★ pool_shift_lp を上げられなかった"
grep -E "LP_OL_DONE" work/logs/lp_ol_chain.log > /dev/null 2>&1 || upload_pool work/pool_hrep_ol "LIBERO-plus の物体配置 追加型の人手再生" || say "★ pool_hrep_ol を上げられなかった"
manifest_kit "LIBERO-plus の物体配置: 人手の追加型・ずれ" || exit 1
say "LP_DATA_DONE マニフェスト $mid"

say "3) LIBERO-90 の物体位置のずれ(78 基タスク × 10)"
./venv/bin/python work/shift_replay.py --pool work/pool_human_l90 --suite libero_90x --skip-base work/evalcfg/l90_unsolvable_base.txt \
  --per-base 10 --out work/pool_shift_l90 --workdir /tmp/shift_wd_l90 --seed 11 > work/logs/shift_l90.log 2>&1
say "   $(tail -1 work/logs/shift_l90.log)"
upload_pool work/pool_shift_l90 "LIBERO-90 の物体位置のずれ: デモを曲げて追従" || say "★ pool_shift_l90 を上げられなかった"
manifest_kit "LIBERO-90 の物体位置のずれを追加" || exit 1
say "SHIFT_CHAIN_DONE マニフェスト $mid"
say "ALL_DATA_DONE マニフェスト $mid"
