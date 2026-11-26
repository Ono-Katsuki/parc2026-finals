#!/bin/bash
# ★ 11/02 R3 の最後の box: 渡した ckpt を全部 export_expert.py で抜き出し(expert の部分 + 設定ファイル + MANIFEST)、HF へ上げる。
#   記録 records/2026-10-30/r3x.md「11/02 最後の箱」。Mac で戻すときの base: 素の π(公開 lerobot/pi05_libero_finetuned_v044 = /work/kit/finals_pi の policy)の
#   「expert 以外の digest」を先に測り、各 ckpt の expert 以外がそれと同じなら公開の重みから戻せる(違えば ★ を出し、HF の pi/r3/r3t2m/ckpt_100000 を base に)。
#   usage: bash ~/r3x/export_all.sh <HF repo> <トークンのファイル> <置き場(リポ内)> <ckpt dir>... >> ~/data/parc/export_all.log 2>&1
#     例: bash ~/r3x/export_all.sh HF_MODELS_USER/parc2026-models ~/data/parc/.hf_token_models pi/r3/expert /work/pi/runs/pi_r3t2m3/ckpt_75000 ...
set -uo pipefail
REPO=$1; TOKF=$2; DST=$3; shift 3
PY=$HOME/venv_pi/bin/python; EX=~/r3x/export_expert.py; OUT=/work/export
say() { echo "$(date -u '+%m/%d %H:%M:%S') export_all: $*"; }
[ -s "$TOKF" ] || { say "★ $TOKF が無い"; exit 1; }
mkdir -p "$OUT"
BASE=/work/kit/finals_pi/model_weights/policy
if [ ! -s "$OUT/base_nonexpert.txt" ]; then
  "$PY" - "$BASE/model.safetensors" > "$OUT/base_nonexpert.txt" <<'PY' || { say "★ 素の π の digest を測れない"; exit 1; }
import sys
sys.path.insert(0, __import__("os").path.expanduser("~/r3x"))
from export_expert import EXPERT, digest
from safetensors import safe_open
with safe_open(sys.argv[1], "pt") as f:
    print(digest(f, [k for k in f.keys() if not k.startswith(EXPERT)]))
PY
fi
REF=$(cat "$OUT/base_nonexpert.txt"); say "素の π の expert 以外 digest ${REF:0:12}"
for ck in "$@"; do
  run=$(basename "$(dirname "$ck")" | sed 's/^pi_//'); st=$(basename "$ck" | sed 's/^ckpt_//')
  [ "$st" = checkpoint ] && st=final
  name=${run}_${st}; d=$OUT/$name
  [ -s "$d/MANIFEST.json" ] && [ -f "$d/.uploaded" ] && { say "  $name は済み"; continue; }
  [ -f "$ck/model.safetensors" ] || { say "★ $ck が無い"; continue; }
  if ! "$PY" "$EX" "$ck" "$d" --ref-nonexpert "$REF"; then
    say "★ $name: expert 以外が素の π と違う → base の照合なしで抜き出す(Mac では HF の r3t2m/ckpt_100000 などで照合)"
    "$PY" "$EX" "$ck" "$d" || { say "★ $name の抜き出しに失敗"; continue; }
  fi
  HF_TOKEN=$(tr -d '\n' < "$TOKF") "$HOME/venv_parc/bin/python" - "$d" "$REPO" "$DST/$name" <<'PY' && touch "$d/.uploaded" && say "  $name → $REPO/$DST/$name" || say "★ $name の上げに失敗"
import sys
from huggingface_hub import HfApi
src, repo, dst = sys.argv[1:4]
HfApi().upload_folder(folder_path=src, path_in_repo=dst, repo_id=repo, repo_type="dataset", ignore_patterns=[".uploaded", "*.tmp"],
                      commit_message=f"r3 expert export {dst}")
PY
done
say "EXPORT_ALL_DONE"
