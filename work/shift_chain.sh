#!/bin/zsh
# 物体位置のずれ(OL 移動型 level 1〜5 と同じ大きさ、配布設定の object_pos_noise)の場面を人手デモから作る(2026-09-30)。
# work/shift_replay.py: デモの init で物体をずらして静止 → 掴む・置く区間を曲げて追従。試走 12/15(品質の基準は後から追加)。
# gap_chain.sh(組み合わせ・壊れる 12 タスク)の後に流す。
#   nohup zsh work/shift_chain.sh >> work/logs/shift_chain.log 2>&1 &
set -uo pipefail
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1
export MAGICK_HOME=${MAGICK_HOME:-/opt/homebrew}
say "待機: gap_chain(GAP_CHAIN_DONE)"
# ★ grep -q + pipefail は待たずに抜けるので出力を捨てる形
until grep -E "GAP_CHAIN_DONE|★" work/logs/gap_chain.log > /dev/null 2>&1; do sleep 120; done
while ps -axo command | grep -E "replay_fas[t].py|shift_repla[y].py|gap_chai[n].sh" > /dev/null; do sleep 60; done
say "開始($(tail -1 work/logs/gap_chain.log))"

say "1) LIBERO-90"
./venv/bin/python work/shift_replay.py --pool work/pool_human_l90 --suite libero_90x --skip-base work/evalcfg/l90_unsolvable_base.txt \
  --per-base 20 --out work/pool_shift_l90 --workdir /tmp/shift_wd_l90 --seed 11 > work/logs/shift_l90.log 2>&1
say "   $(tail -1 work/logs/shift_l90.log)"
say "2) LIBERO-plus"
./venv/bin/python work/shift_replay.py --pool work/pool_human_lp40 --suite libero_spatial --skip-base work/evalcfg/unsolvable_base.txt \
  --per-base 20 --out work/pool_shift_lp --workdir /tmp/shift_wd_lp --seed 11 > work/logs/shift_lp.log 2>&1
say "   $(tail -1 work/logs/shift_lp.log)"

say "3) HF_DATA2_USER へ"
for d in work/pool_shift_l90 work/pool_shift_lp; do
  [ -n "$(ls $d/*.npz 2>/dev/null | head -1)" ] || { say "★ $d が空"; continue; }
  name=${d:t}
  for try in 1 2 3; do
    HF_TOKEN=$(cat ~/.hf_token_data2) ./venv/bin/python - "$d" "$name" <<'PY' && break
import os, sys, glob
from huggingface_hub import HfApi
d, name = sys.argv[1:3]
api = HfApi(token=os.environ["HF_TOKEN"])
api.upload_folder(folder_path=d, path_in_repo=name, repo_id="HF_DATA2_USER/parc2026-data2", repo_type="dataset",
                  commit_message=f"add {name}(物体位置のずれ: デモを曲げて追従)")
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
git add work/evalcfg/r2_manifest.json && git commit -q -m "R2 マニフェスト $mid(物体位置のずれ 2 プールを追加)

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
say "SHIFT_CHAIN_DONE マニフェスト $mid"
